"""Frozen-weight root and leaf inference with optional CUDA graph replay."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from engine import ACTION_COUNT

from .models import EntityAttentionActorCritic, HORIZONS, MLPActorCritic, Prediction


def measured(profile, stage, function, *args):
    if profile is None:
        return function(*args)
    start = perf_counter_ns()
    try:
        return function(*args)
    finally:
        profile[stage] += perf_counter_ns() - start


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
    eager: Prediction | None
    profile: Counter | None

    def result(self):
        if self.capture is None:
            prediction = self.eager
            if self.root:
                return prediction
            return prediction.logits.contiguous().numpy(), prediction.value.contiguous().numpy()
        capture = self.capture
        capture.ready.synchronize()
        if self.profile is not None:
            stages = ("h2d", "gpu", "d2h")
            prefix = "root" if self.root else "leaf"
            events = (*capture.events, capture.ready)
            for stage, first, last in zip(stages, events, events[1:]):
                self.profile[f"{prefix}_{stage}"] += int(first.elapsed_time(last) * 1_000_000)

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

    A CUDA request owns its slot until result() completes. Root batches include
    auxiliary heads. Leaf batches copy only logits and value to the host.
    """

    def __init__(self, agent, *, profile=None):
        self.agent = agent
        model = agent.model
        self.independent_batches = (
            type(model) in (EntityAttentionActorCritic, MLPActorCritic)
            and all(not part.training and not isinstance(part, _BatchNorm)
                    and not part._forward_hooks and not part._forward_pre_hooks for part in model.modules())
        )
        self.use_graph = self.independent_batches and agent.device.type == "cuda" and agent.amp
        self.profile = profile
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
            pred = self.agent.predict_batch(tokens, masks)
            return _Pending(count, root, None, Prediction(*(head.float().cpu() for head in pred)), None)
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

    def predict(self, tokens, masks):
        self.refresh_weights()
        return self.launch(tokens, masks).result()

    def predict_root(self, tokens, masks):
        self.refresh_weights()
        return self.launch(tokens, masks, root=True).result()
