"""Batch paired-game policies sharing network weights and inference settings."""

from collections import defaultdict

from agents import GreedyAgent, RandomAgent


def choose_batch(cases, backend, telemetry, evaluators, *, double_buffer=False, search_rng="mt19937"):
    def observation(obs, position):
        return backend.unpack(position) if obs is None else obs

    actions = [None] * len(cases)
    groups = defaultdict(list)
    for index, (policy, obs, mask, position) in enumerate(cases):
        neural = getattr(policy, "neural", policy)
        if position is not None and type(policy) is GreedyAgent:
            actions[index] = position.greedy_action(mask.bits)
        elif type(policy) is RandomAgent:
            actions[index] = policy.select_action(obs, mask)
        elif hasattr(neural, "predict_batch") and mask.bits.bit_count() > 1:
            groups[(neural.model, neural.amp)].append((index, neural))
        elif position is not None and mask.bits.bit_count() == 1:
            # Hybrid bypasses the model on a forced move. A plain neural
            # policy still samples at nonzero temperature.
            from agents.hybrid import HybridAgent
            from agents.neural import NeuralAgent

            if type(policy) is HybridAgent:
                actions[index] = policy.select_action(obs, mask)
            elif type(policy) is NeuralAgent:
                if neural.temperature == 0:
                    actions[index] = next(mask.actions())
                else:
                    groups[(neural.model, neural.amp)].append((index, neural))
            else:
                actions[index] = policy.select_action(observation(obs, position), mask)
        else:
            actions[index] = policy.select_action(observation(obs, position), mask)
    if not groups:
        return actions

    import torch

    from agents.hybrid import HybridAgent, HybridDecision
    from nn.models import Prediction
    from nn.native_inference import NativeEvaluator
    from search.gumbel import SearchRequest, gumbel_search_batch
    from search.gumbel_native import NativeSearchRequest, native_search_batch

    for key, group in groups.items():
        scorer = group[0][1]
        rows = [cases[index] for index, _ in group]
        config = scorer.model.config
        guided = any(isinstance(policy, HybridAgent) and policy.search.plan_prior_weight for policy, *_ in rows)
        python = backend is None or config.plan is not None or guided
        if python:
            inputs = [(observation(obs, position), mask) for _, obs, mask, position in rows]
            prediction = scorer.predict_observations(inputs)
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
            if python:
                obs = inputs[row][0]
            target = obs.rules.target_points if python else position.target_points
            decision = neural.describe(logits, target)
            if isinstance(policy, HybridAgent):
                plan = policy.plan(obs, mask, decision) if python else policy.plan(
                    None, mask, decision, native_position=position,
                )
                if isinstance(plan, HybridDecision):
                    actions[index] = plan.action
                else:
                    request = (SearchRequest(obs, mask, decision, policy.rng, policy.search) if python else
                               NativeSearchRequest(mask, decision, policy.rng, policy.search, search_rng))
                    pending.append((index, policy, plan, position, request))
            else:
                actions[index] = decision.action
        if pending:
            requests = [request for *_, request in pending]
            if python:
                if search_rng == "xoshiro":
                    raise ValueError("xoshiro search requires a model supported by native search")
                results = gumbel_search_batch(requests, scorer, telemetry)
            else:
                results = native_search_batch(backend, [position for _, _, _, position, _ in pending],
                                              requests, scorer, telemetry, evaluator=evaluators[key],
                                              double_buffer=double_buffer)
            for (index, policy, reasons, _, _), result in zip(pending, results, strict=True):
                actions[index] = policy.finish_search(result, reasons).action
    return actions
