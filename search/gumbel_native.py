"""Exchange one contiguous leaf batch per native search wave."""

from dataclasses import dataclass

import torch

from engine import ACTION_COUNT

from .gumbel import SearchResult


@dataclass
class _CapturedLeaves:
    graph: torch.cuda.CUDAGraph
    tokens: torch.Tensor
    masks: torch.Tensor
    host_tokens: torch.Tensor
    host_masks: torch.Tensor
    output: torch.Tensor


class NativeLeafEvaluator:
    """Reuse the GPU launch sequence while the rollout weights are frozen."""

    def __init__(self, agent):
        self.agent = agent
        self._use_graph = agent.device.type == "cuda" and agent.amp
        self._captured = {}

    def batch_width(self, count):
        return 1 << (count - 1).bit_length() if self._use_graph else count

    def _capture(self, tokens, masks, width):
        device = self.agent.device
        # Repeat one valid position in padding slots to keep attention well-defined.
        static_tokens = tokens[:1].to(device).repeat(width, 1, 1)
        static_masks = masks[:1].to(device).repeat(width, 1)
        host_tokens = torch.empty(static_tokens.shape, dtype=tokens.dtype, pin_memory=True)
        host_masks = torch.empty(static_masks.shape, dtype=masks.dtype, pin_memory=True)
        current = torch.cuda.current_stream(device)
        warmup = torch.cuda.Stream(device)
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                self.agent.model(static_tokens, static_masks)
        current.wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            prediction = self.agent.model(static_tokens, static_masks)
            output = torch.cat((prediction.logits.flatten(), prediction.value))
        return _CapturedLeaves(graph, static_tokens, static_masks, host_tokens, host_masks, output)

    @torch.inference_mode()
    def predict(self, tokens, masks):
        tokens, masks = torch.from_numpy(tokens), torch.from_numpy(masks)
        if not self._use_graph:
            prediction = self.agent.predict_batch(tokens, masks)
            return (prediction.logits.float().cpu().contiguous().numpy(),
                    prediction.value.float().cpu().contiguous().numpy())

        count = len(tokens)
        width = self.batch_width(count)
        capture = self._captured.get(width)
        with torch.cuda.device(self.agent.device):
            if capture is None:
                capture = self._captured[width] = self._capture(tokens, masks, width)
            capture.host_tokens[:count].copy_(tokens)
            capture.host_masks[:count].copy_(masks)
            capture.tokens[:count].copy_(capture.host_tokens[:count], non_blocking=True)
            capture.masks[:count].copy_(capture.host_masks[:count], non_blocking=True)
            capture.graph.replay()
            result = capture.output.cpu().numpy()
        # Only real leaf rows are returned to the Rust search.
        return result[:count * ACTION_COUNT].reshape(count, ACTION_COUNT), result[width * ACTION_COUNT:][:count]


def native_search_batch(backend, positions, requests, agent, telemetry=None, *, evaluator=None):
    rng_states = [request.rng.getstate() for request in requests]
    jobs = []
    for position, request, (_, random_state, _) in zip(positions, requests, rng_states, strict=True):
        config = request.config
        settings = (config.simulations, config.depth, config.candidates, config.value_weight,
                    config.gumbel_scale, config.q_norm == "minmax", config.turn_depth, config.c_visit, config.c_scale)
        jobs.append((position, request.mask.bits, request.policy.probabilities, request.policy.value,
                     random_state, settings))
    search = backend.module.SearchBatch(jobs, agent.model.config.physics_enabled)
    scorer = evaluator if evaluator is not None else NativeLeafEvaluator(agent)
    while (batch := search.next_batch()) is not None:
        tokens, masks = batch
        search.submit(*scorer.predict(tokens, masks))
        if telemetry is not None:
            width = scorer.batch_width(len(tokens))
            telemetry.update(leaf_batches=1, leaf_rows=len(tokens), inference_rows=width)
            telemetry["max_leaf_batch"] = max(telemetry["max_leaf_batch"], len(tokens))
            telemetry["max_inference_batch"] = max(telemetry["max_inference_batch"], width)

    results = []
    for request, (version, _, gaussian), (action, policy, value, visits, max_depth, mean_depth, advanced) in zip(
        requests, rng_states, search.results(), strict=True,
    ):
        request.rng.setstate((version, tuple(advanced), gaussian))
        results.append(SearchResult(action, tuple(policy), value, tuple(visits), max_depth, mean_depth))
    return results
