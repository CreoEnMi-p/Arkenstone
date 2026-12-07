"""Batch paired-game policies sharing network weights and inference settings."""

from collections import defaultdict
from time import perf_counter_ns


def choose_batch(cases, backend, telemetry, evaluators):
    actions = [None] * len(cases)
    timings = [0] * len(cases)
    groups = defaultdict(list)
    for index, (policy, obs, mask, _) in enumerate(cases):
        neural = getattr(policy, "neural", policy)
        if hasattr(neural, "predict_batch") and mask.bits.bit_count() > 1:
            groups[(neural.model, neural.amp)].append((index, neural))
        else:
            start = perf_counter_ns()
            actions[index] = policy.select_action(obs, mask)
            timings[index] = perf_counter_ns() - start
    if not groups:
        return actions, timings

    import torch

    from agents.hybrid import HybridAgent, HybridDecision
    from nn.models import Prediction
    from search.gumbel import SearchRequest, gumbel_search_batch
    from search.gumbel_native import NativeLeafEvaluator, native_search_batch

    for key, group in groups.items():
        start = perf_counter_ns()
        scorer = group[0][1]
        rows = [cases[index] for index, _ in group]
        if backend is None:
            prediction = scorer.predict_observations([(obs, mask) for _, obs, mask, _ in rows])
        else:
            tokens, masks = backend.encode([position for *_, position in rows],
                                            [mask for _, _, mask, _ in rows], scorer.model.config.physics_enabled)
            prediction = scorer.predict_batch(torch.from_numpy(tokens), torch.from_numpy(masks))
        pending = []
        for row, (index, neural) in enumerate(group):
            policy, obs, mask, position = cases[index]
            logits = Prediction(*(value[row:row + 1] for value in prediction))
            decision = neural.describe(logits, obs.rules.target_points)
            if isinstance(policy, HybridAgent):
                plan = policy.plan(obs, mask, decision)
                if isinstance(plan, HybridDecision):
                    actions[index] = plan.action
                else:
                    request = SearchRequest(obs, mask, decision, policy.rng, policy.search)
                    pending.append((index, policy, plan, position, request))
            else:
                actions[index] = decision.action
        if pending:
            requests = [request for *_, request in pending]
            if backend is None:
                results = gumbel_search_batch(requests, scorer, telemetry)
            else:
                if key not in evaluators:
                    evaluators[key] = NativeLeafEvaluator(scorer)
                results = native_search_batch(backend, [position for _, _, _, position, _ in pending],
                                              requests, scorer, telemetry, evaluator=evaluators[key])
            for (index, policy, reasons, _, _), result in zip(pending, results, strict=True):
                actions[index] = policy.finish_search(result, reasons).action
        elapsed = perf_counter_ns() - start
        for index, _ in group:
            timings[index] = elapsed / len(group)
    return actions, timings
