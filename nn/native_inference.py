"""Frozen-weight root and leaf inference with optional CUDA graph replay."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm

from engine import ACTION_COUNT

from .models import EntityAttentionActorCritic, HORIZONS, MLPActorCritic, Prediction


def measured(profile, stage, function, *args, **kwargs):
    if profile is None:
        return function(*args, **kwargs)
    start = perf_counter_ns()
    try:
        return function(*args, **kwargs)
    finally:
        profile[stage] += perf_counter_ns() - start


def _record_cuda(profile, root, events):
    prefix = "root" if root else "leaf"
    for stage, first, last in zip(("h2d", "gpu", "d2h"), events, events[1:]):
        profile[f"{prefix}_{stage}"] += int(first.elapsed_time(last) * 1_000_000)


@dataclass
class _CapturedBatch:
    graph: torch.cuda.CUDAGraph
    tokens: torch.Tensor
    masks: torch.Tensor
    host_tokens: torch.Tensor
    host_masks: torch.Tensor
    output: torch.Tensor
    host_output: torch.Tensor
    events: tuple
    ready: torch.cuda.Event

    def enqueue(self, tokens, masks, count):
        self.host_tokens[:count].copy_(tokens)
        self.host_masks[:count].copy_(masks)
        if self.events:
            self.events[0].record()
        self.tokens[:count].copy_(self.host_tokens[:count], non_blocking=True)
        self.masks[:count].copy_(self.host_masks[:count], non_blocking=True)
        if self.events:
            self.events[1].record()
        self.graph.replay()
        if self.events:
            self.events[2].record()
        self.host_output.copy_(self.output, non_blocking=True)
        self.ready.record()


@dataclass
class _Pending:
    count: int
    root: bool
    capture: _CapturedBatch | None
    eager: tuple[torch.Tensor, ...] | None
    profile: Counter | None

    def result(self):
        if self.capture is None:
            if self.root:
                return Prediction(*self.eager)
            return tuple(head.contiguous().numpy() for head in self.eager)
        capture = self.capture
        capture.ready.synchronize()
        if self.profile is not None:
            _record_cuda(self.profile, self.root, (*capture.events, capture.ready))

        count, width = self.count, len(capture.tokens)
        output = capture.host_output
        logits = output[: count * ACTION_COUNT].reshape(count, ACTION_COUNT)
        offset = width * ACTION_COUNT
        value = output[offset: offset + count]
        if not self.root:
            return logits.numpy(), value.numpy()
        offset += width
        horizon_size = 2 * len(HORIZONS)
        horizons = output[offset: offset + count * horizon_size].reshape(count, 2, len(HORIZONS))
        offset += width * horizon_size
        return Prediction(logits, value, horizons, output[offset: offset + count])


class NativeEvaluator:
    """One evaluator per frozen-weight rollout or evaluation scope.

    A CUDA request owns its slot until result() completes. The returned views
    must be consumed before reusing that slot. Root batches include auxiliary
    heads. Leaf batches copy only logits and value to the host.
    """

    def __init__(self, agent, *, profile=None, leaf_runtime=None):
        self.agent = agent
        model = agent.model
        self.independent_batches = (
            type(model) in (EntityAttentionActorCritic, MLPActorCritic)
            and all(not part.training and not isinstance(part, _BatchNorm)
                    and not part._forward_hooks and not part._forward_pre_hooks for part in model.modules())
        )
        self.use_graph = self.independent_batches and agent.device.type == "cuda" and agent.amp
        self.profile = profile
        self.leaf_runtime = leaf_runtime
        self._captured = {}
        self._revision = None

    def refresh_weights(self):
        if self.use_graph:
            model = self.agent.model
            revision = tuple((id(tensor), tensor._version) for tensor in (*model.parameters(), *model.buffers()))
            if revision != self._revision:
                self._captured.clear()
                self._revision = revision

    def batch_width(self, count):
        return 1 << (count - 1).bit_length() if self.use_graph else count

    def _capture(self, tokens, masks, width, root):
        device = self.agent.device
        # Seed the padding with a valid row. Later requests overwrite their
        # own rows only, so stale padding is deliberately safe to ignore.
        x = tokens[:1].to(device).repeat(width, 1, 1)
        m = masks[:1].to(device).repeat(width, 1)
        host_x = torch.empty(x.shape, dtype=tokens.dtype, pin_memory=True)
        host_m = torch.empty(m.shape, dtype=masks.dtype, pin_memory=True)
        current = torch.cuda.current_stream(device)
        warmup = torch.cuda.Stream(device)
        warmup.wait_stream(current)
        model = self.agent.model
        with torch.cuda.stream(warmup), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                model(x, m)
        current.wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            prediction = model(x, m)
            heads = prediction if root else prediction[:2]
            output = torch.cat(tuple(head.flatten() for head in heads))
        host_output = torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
        profiling = self.profile is not None
        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) if profiling else ()
        return _CapturedBatch(graph, x, m, host_x, host_m, output, host_output, events,
                              torch.cuda.Event(enable_timing=profiling))

    @torch.inference_mode()
    def launch(self, tokens, masks, *, root=False, lane=0):
        if not isinstance(tokens, torch.Tensor):
            tokens, masks = torch.from_numpy(tokens), torch.from_numpy(masks)
        count = len(tokens)
        if not self.use_graph:
            output = self._eager(tokens, masks, root)
            return _Pending(count, root, None, output, None)
        width = self.batch_width(count)
        key = root, lane, width
        with torch.cuda.device(self.agent.device):
            capture = self._captured.get(key)
            if capture is None:
                capture = self._captured[key] = measured(
                    self.profile, "graph_capture_wall", self._capture, tokens, masks, width, root,
                )
            capture.enqueue(tokens, masks, count)
        return _Pending(count, root, capture, None, self.profile)

    def _eager(self, tokens, masks, root):
        agent = self.agent
        if self.profile is None or agent.device.type != "cuda":
            prediction = agent.predict_batch(tokens, masks)
            return tuple(head.float().cpu() for head in (prediction if root else prediction[:2]))
        with torch.cuda.device(agent.device):
            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
            events[0].record()
            tokens, masks = tokens.to(agent.device), masks.to(agent.device)
            events[1].record()
            prediction = agent.predict_batch(tokens, masks)
            events[2].record()
            output = tuple(head.float().cpu() for head in (prediction if root else prediction[:2]))
            events[3].record()
            events[3].synchronize()
        _record_cuda(self.profile, root, events)
        return output

    def predict(self, tokens, masks):
        self.refresh_weights()
        return self.launch(tokens, masks).result()

    def predict_root(self, tokens, masks):
        self.refresh_weights()
        return self.launch(tokens, masks, root=True).result()


class LeafEvaluator:
    """Run one combined root/leaf inference batch with reusable buffers.

    Rust writes directly into the NumPy views of the host inputs. The caller
    consumes returned rows before starting another batch.
    """

    def __init__(self, agent, capacity, *, compile_model=False, unpadding=False):
        if capacity < 1:
            raise ValueError("inference capacity must be positive")
        model = agent.model
        if unpadding and (not model.config.color_entities or model.config.plan is not None):
            raise ValueError("unpadding requires the Color-Attention layout without plan tokens")
        if compile_model and agent.device.type != "cuda":
            raise ValueError("reduce-overhead compilation requires CUDA")
        if compile_model and unpadding:
            raise ValueError("select dense compilation or variable-length unpadding for this evaluator")
        self.agent = agent
        self.capacity = capacity
        self.unpadding = unpadding
        self.fixed = compile_model
        self.compiled = torch.compile(model, mode="reduce-overhead", dynamic=False, fullgraph=True) if compile_model else model
        pinned = agent.device.type == "cuda"
        entities = model.config.entity_rows
        from .encoding import PHYSICS_WIDTH, RAW_WIDTH

        self.tokens = torch.empty((capacity, entities, RAW_WIDTH + PHYSICS_WIDTH), dtype=torch.float32, pin_memory=pinned)
        self.masks = torch.empty((capacity, ACTION_COUNT), dtype=torch.bool, pin_memory=pinned)
        self.token_view = self.tokens.numpy()
        self.mask_view = self.masks.numpy()
        output_width = ACTION_COUNT + 1 + (2 * len(HORIZONS) + 1 if unpadding else 0)
        self.output = torch.empty(capacity * output_width, dtype=torch.float32, pin_memory=pinned)
        self.device_tokens = torch.empty_like(self.tokens, device=agent.device) if pinned else self.tokens
        self.device_masks = torch.empty_like(self.masks, device=agent.device) if pinned else self.masks
        self.inference_rows = 0
        self.valid_rows = 0

    def evaluate(self, count):
        return tuple(head.numpy() for head in self._evaluate(count, root=False))

    def evaluate_root(self, count):
        """Return all heads from the unpadded model as views of the host buffer."""
        if not self.unpadding:
            raise ValueError("buffered root inference requires unpadding")
        return Prediction(*self._evaluate(count, root=True))

    @torch.inference_mode()
    def _evaluate(self, count, *, root):
        if not 0 < count <= self.capacity:
            raise ValueError("inference row count is outside the buffer")
        width = self.capacity if self.fixed else count
        if width > count:
            self.tokens[count:width].copy_(self.tokens[:1].expand(width - count, -1, -1))
            self.masks[count:width].copy_(self.masks[:1].expand(width - count, -1))
        x, masks = self.device_tokens[:width], self.device_masks[:width]
        if self.agent.device.type == "cuda":
            x.copy_(self.tokens[:width], non_blocking=True)
            masks.copy_(self.masks[:width], non_blocking=True)
        with torch.autocast(self.agent.device.type, dtype=torch.bfloat16, enabled=self.agent.amp,
                            cache_enabled=False):
            if self.unpadding:
                heads = self._unpadded(x, masks, width, root=root)
            else:
                heads = self.compiled(x, masks)[:2]
        live = tuple(head[:count] for head in heads)
        sizes = [head.numel() for head in live]
        output = self.output[:sum(sizes)]
        # A single blocking copy also fences reuse of the pinned inputs.
        output.copy_(torch.cat(tuple(head.flatten() for head in live)), non_blocking=False)
        self.inference_rows += width
        self.valid_rows += count
        return tuple(part.view_as(head) for part, head in zip(output.split(sizes), live, strict=True))

    def _unpadded(self, tokens, masks, count, *, root):
        present = self.token_view[:count, :, 0] != 0
        lengths = present.sum(axis=1)
        heads = None
        for length in np.unique(lengths):
            subset = np.flatnonzero(lengths == length)
            compact = np.nonzero(present[subset])[1].reshape(len(subset), length)
            rows = torch.from_numpy(subset).to(tokens.device)
            indices = torch.from_numpy(compact).to(tokens.device)
            prediction = self.agent.model.forward_unpadded(tokens[rows], masks[rows], indices)
            selected = prediction if root else prediction[:2]
            if heads is None:
                heads = tuple(head.new_empty((count, *head.shape[1:])) for head in selected)
            for head, batch in zip(heads, selected, strict=True):
                head.index_copy_(0, rows, batch)
        return heads
