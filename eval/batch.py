"""Batch paired-game policies sharing network weights and inference settings."""

from collections import defaultdict

from agents import GreedyAgent, RandomAgent


def _unpadded_roots(backend, rows, runtime, physics, *, sample):
    for start in range(0, len(rows), runtime.capacity):
        positions = [(position, mask.bits) for _, _, mask, position in rows[start:start + runtime.capacity]]
        backend.encode_into(positions, runtime.token_view, runtime.mask_view, physics, color_entities=True)
        prediction = runtime.evaluate_root(len(positions))
        if sample:
            # Temperature sampling uses each agent's generator on the model device.
            prediction = prediction._replace(logits=prediction.logits.to(runtime.agent.device))
        yield prediction


def choose_batch(cases, backend, telemetry, evaluators, *, double_buffer=False, search_rng="mt19937",
                 compile_model=False, unpadding=False, inference_batch=256):
    def observation(obs, position):
        return backend.unpack(position) if obs is None else obs

    actions = [None] * len(cases)
    groups = defaultdict(list)
    for index, (policy, obs, mask, position) in enumerate(cases):
        neural = getattr(policy, "neural", policy)
        if position is not None and hasattr(policy, "select_native"):
            actions[index] = policy.select_native(backend, position, mask, telemetry, search_rng=search_rng,
                                                  wave_samples=policy.wave_samples,
                                                  dominant_stop=policy.dominant_stop)
        elif position is not None and type(policy) is GreedyAgent:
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
    from nn.native_inference import LeafEvaluator, NativeEvaluator
    from search.gumbel import SearchRequest, gumbel_search_batch
    from search.gumbel_native import NativeSearchRequest, native_search_batch

    for key, group in groups.items():
        scorer = group[0][1]
        rows = [cases[index] for index, _ in group]
        config = scorer.model.config
        guided = any(isinstance(policy, HybridAgent) and policy.search.plan_prior_weight for policy, *_ in rows)
        python = backend is None or config.plan is not None or guided
        if python:
            if compile_model or unpadding:
                raise ValueError("buffered evaluation requires a native model without plan tokens")
            inputs = [(observation(obs, position), mask) for _, obs, mask, position in rows]
            batches = (scorer.predict_observations(inputs),)
        else:
            key = key, compile_model, unpadding, inference_batch
            if key not in evaluators:
                runtime = None
                if compile_model or unpadding:
                    runtime = LeafEvaluator(scorer, inference_batch, compile_model=compile_model, unpadding=unpadding)
                evaluators[key] = NativeEvaluator(scorer, leaf_runtime=runtime)
            evaluator = evaluators[key]
            sample = any(neural.temperature != 0 for _, neural in group)
            if unpadding:
                batches = _unpadded_roots(backend, rows, evaluator.leaf_runtime, config.physics_enabled, sample=sample)
            else:
                tokens, masks = backend.encode([position for *_, position in rows], [mask for _, _, mask, _ in rows],
                                               config.physics_enabled, color_entities=config.color_entities)
                prediction = (scorer.predict_batch(torch.from_numpy(tokens), torch.from_numpy(masks)) if sample
                              else evaluator.predict_root(tokens, masks))
                batches = (prediction,)
        predictions = (Prediction(*(head[row:row + 1] for head in batch))
                       for batch in batches for row in range(len(batch.logits)))
        pending = []
        for row, ((index, neural), prediction) in enumerate(zip(group, predictions, strict=True)):
            policy, obs, mask, position = cases[index]
            if python:
                obs = inputs[row][0]
            target = obs.rules.target_points if python else position.target_points
            decision = neural.describe(prediction, target)
            if isinstance(policy, HybridAgent):
                plan = policy.plan(obs, mask, decision) if python else policy.plan(
                    None, mask, decision, native_position=position,
                )
                if isinstance(plan, HybridDecision):
                    actions[index] = plan.action
                else:
                    request = (SearchRequest(obs, mask, decision, policy.rng, policy.search) if python else
                               NativeSearchRequest(mask, decision, policy.rng, policy.search, search_rng, policy.reuse))
                    pending.append((index, policy, plan, position, request))
            else:
                actions[index] = decision.action
        if pending:
            requests = [request for *_, request in pending]
            if python:
                if search_rng == "xoshiro" or any(policy.wave_samples != 1 or policy.dominant_stop
                                                  for _, policy, *_ in pending):
                    raise ValueError("native search settings require a model supported by native search")
                results = gumbel_search_batch(requests, scorer, telemetry)
            else:
                schedules = defaultdict(list)
                for i, (_, policy, *_rest) in enumerate(pending):
                    schedules[(policy.wave_samples, policy.dominant_stop)].append(i)
                results = [None] * len(pending)
                for (samples, stop), indices in schedules.items():
                    outcome = native_search_batch(
                        backend, [pending[i][3] for i in indices], [requests[i] for i in indices],
                        scorer, telemetry, evaluator=evaluators[key], double_buffer=double_buffer,
                        wave_samples=samples, dominant_stop=stop,
                    )
                    for i, result in zip(indices, outcome, strict=True):
                        results[i] = result
            for (index, policy, reasons, _, _), result in zip(pending, results, strict=True):
                actions[index] = policy.finish_search(result, reasons).action
    return actions
