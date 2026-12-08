"""Batch paired-game policies sharing network weights and inference settings."""

from collections import defaultdict


def choose_batch(cases, backend, telemetry, evaluators, *, double_buffer=False):
    actions = [None] * len(cases)
    groups = defaultdict(list)
    for index, (policy, obs, mask, _) in enumerate(cases):
        neural = getattr(policy, "neural", policy)
        if hasattr(neural, "predict_batch") and mask.bits.bit_count() > 1:
            groups[(neural.model, neural.amp)].append((index, neural))
        else:
            actions[index] = policy.select_action(obs, mask)
    if not groups:
        return actions

    import torch

    from agents.hybrid import HybridAgent, HybridDecision
    from nn.models import Prediction
    from nn.native_inference import NativeEvaluator
    from search.gumbel import SearchRequest, gumbel_search_batch
    from search.gumbel_native import native_search_batch

    for key, group in groups.items():
        scorer = group[0][1]
        rows = [cases[index] for index, _ in group]
        config = scorer.model.config
        guided = any(isinstance(policy, HybridAgent) and policy.search.plan_prior_weight for policy, *_ in rows)
        python = (backend is None or config.plan is not None or guided
                  or (config.color_entities and not backend.supports_color_entities))
        if python:
            prediction = scorer.predict_observations([(obs, mask) for _, obs, mask, _ in rows])
        else:
            tokens, masks = backend.encode([position for *_, position in rows],
                                            [mask for _, _, mask, _ in rows], config.physics_enabled, color_entities=config.color_entities)
            if key not in evaluators:
                evaluators[key] = NativeEvaluator(scorer)
            if all(neural.temperature == 0 for _, neural in group):
                prediction = evaluators[key].predict_root(tokens, masks)
            else:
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
            if python:
                results = gumbel_search_batch(requests, scorer, telemetry)
            else:
                results = native_search_batch(backend, [position for _, _, _, position, _ in pending],
                                              requests, scorer, telemetry, evaluator=evaluators[key],
                                              double_buffer=double_buffer)
            for (index, policy, reasons, _, _), result in zip(pending, results, strict=True):
                actions[index] = policy.finish_search(result, reasons).action
    return actions
