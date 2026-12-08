"""Verify decision and numerical equivalence on reachable standard positions."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch

from agents import GreedyAgent
from agents.neural import NeuralAgent
from engine import WorldState
from engine.catalog_cli import load_catalog
from engine.native import NativeBackend, load_native
from nn.checkpoints import load_checkpoint
from nn.export_onnx import verify_onnx
from nn.native_inference import LeafEvaluator, NativeEvaluator
from nn.onnx_inference import OnnxCpuEvaluator
from search.gumbel import SearchConfig
from search.gumbel_native import NativeSearchRequest, native_search_batch
from train.common import add_runtime_args, configure_runtime, write_json


def _positions(catalog, rng, count):
    greedy = GreedyAgent()
    while count:
        world = WorldState.new(catalog, seed=rng.getrandbits(64))
        while count and world.winners is None:
            mask = world.legal_mask()
            obs = world.get_observation(world.active_player)
            yield obs, mask
            count -= 1
            action = (greedy.select_action(obs, mask) if rng.random() < 0.65
                      else rng.choice(tuple(mask.actions())))
            world.step(action)


def _load_buffer(runtime, tokens, masks):
    count = len(tokens)
    runtime.tokens[:count].copy_(tokens)
    runtime.masks[:count].copy_(masks)
    return runtime.evaluate(count)


def _compare(logits, values, expected, masks):
    allowed = np.asarray(masks)
    if not np.isfinite(logits[allowed]).all() or not np.isfinite(values).all() or not np.isneginf(logits[~allowed]).all():
        raise AssertionError("inference produced invalid values or changed the legal mask")
    return (float(np.max(np.abs(logits[allowed] - expected.logits.numpy()[allowed]))),
            float(np.max(np.abs(values - expected.value.numpy()))),
            int(np.sum(logits.argmax(1) == expected.logits.numpy().argmax(1))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=1000)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--int8", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wave-checks", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.positions, args.simulations, args.batch) < 1 or not 0 <= args.wave_checks <= args.positions:
        parser.error("position, simulation and batch counts must be positive")
    if args.cards is None or args.nobles is None:
        parser.error("verification requires the standard catalog")
    args.standard_counts = True
    catalog, _ = load_catalog(args, parser)
    device = configure_runtime(args, parser)
    model, _ = load_checkpoint(args.checkpoint, device)
    agent = NeuralAgent(model, amp=args.amp)
    config = model.config
    if not config.color_entities or config.plan is not None:
        parser.error("verification needs a Color-Attention checkpoint without plan tokens")
    backend = NativeBackend(load_native("rust", color_entities=True), catalog, 8)
    scorer = NativeEvaluator(agent)
    rng = Random(args.seed)
    boards = list(_positions(catalog, rng, args.positions))
    batches = []
    report = {"positions": args.positions, "selected_actions_equal": 0, "simulations_base": 0,
              "simulations_early": 0, "unpadding_logits": 0.0, "unpadding_value": 0.0}
    # Validate the mathematical transform in FP32 independently of AMP.
    precise = NeuralAgent(model, amp=False)
    unpadded = LeafEvaluator(precise, args.batch, unpadding=True)
    search = SearchConfig(args.simulations, auto_candidates=True, c_scale=0.2)
    for i in range(0, len(boards), args.batch):
        obs, masks = map(tuple, zip(*boards[i:i + args.batch], strict=True))
        positions = [backend.pack(row) for row in obs]
        x, m = backend.encode(positions, masks, config.physics_enabled, color_entities=True)
        tokens, allowed = torch.from_numpy(x), torch.from_numpy(m)
        batches.append((tokens, allowed))
        with torch.inference_mode():
            dense = precise.predict_batch(tokens, allowed)
        dense = type(dense)(*(head.cpu() for head in dense))
        logits, values = _load_buffer(unpadded, tokens, allowed)
        logit_error, value_error, argmax = _compare(logits, values, dense, m)
        if not max(logit_error, value_error) < 1e-5 or argmax != len(tokens):
            raise AssertionError(f"unpadded model differs at batch {i}: {logit_error=}, {value_error=}, {argmax=}")
        report["unpadding_logits"] = max(report["unpadding_logits"], logit_error)
        report["unpadding_value"] = max(report["unpadding_value"], value_error)

        prediction = scorer.predict_root(x, m)
        decisions = [agent.describe(type(prediction)(*(head[row:row + 1] for head in prediction)),
                                    observation.rules.target_points)
                     for row, observation in enumerate(obs)]
        seeds = [rng.getrandbits(64) for _ in obs]

        def evaluate(stop):
            requests = [NativeSearchRequest(mask, policy, Random(seed), search)
                        for mask, policy, seed in zip(masks, decisions, seeds, strict=True)]
            return native_search_batch(backend, positions, requests, agent, evaluator=scorer, dominant_stop=stop)

        baseline, optimized = evaluate(False), evaluate(True)
        if [row.action for row in baseline] != [row.action for row in optimized]:
            raise AssertionError(f"early stop changed the selected action at batch {i}")
        report["selected_actions_equal"] += len(obs)
        report["simulations_base"] += sum(sum(row.visits) for row in baseline)
        report["simulations_early"] += sum(sum(row.visits) for row in optimized)
        if i < args.wave_checks:
            comparison = report.setdefault("leaf_waves_at_128", {"wave_1": [], "wave_8": []})
            for row in range(min(len(obs), args.wave_checks - i)):
                for samples in (1, 8):
                    counts = Counter()
                    full = SearchConfig(128, auto_candidates=True)
                    request = NativeSearchRequest(masks[row], decisions[row], Random(seeds[row]), full)
                    result = native_search_batch(backend, positions[row:row + 1], [request], agent,
                                                 telemetry=counts, evaluator=scorer, wave_samples=samples)[0]
                    if sum(result.visits) != 128:
                        raise AssertionError("wave scheduling changed the search budget")
                    comparison[f"wave_{samples}"].append(counts["leaf_batches"])
        if (i // args.batch + 1) % 8 == 0:
            print(f"validated {i + len(obs)}/{len(boards)} positions", flush=True)

    if args.onnx:
        report["onnx_fp32"] = verify_onnx(model, args.onnx, batches)
    if args.int8:
        quantized = OnnxCpuEvaluator(args.int8)
        stats = {"logits": 0.0, "value": 0.0, "argmax_equal": 0}
        for tokens, masks in batches:
            with torch.inference_mode():
                expected = precise.predict_batch(tokens, masks)
            expected = type(expected)(*(head.cpu() for head in expected))
            logit, value, same = _compare(*quantized.predict(tokens, masks), expected, masks)
            stats.update(logits=max(stats["logits"], logit), value=max(stats["value"], value),
                         argmax_equal=stats["argmax_equal"] + same)
        report["onnx_int8"] = stats
    if args.compile:
        compiled = LeafEvaluator(agent, args.batch, compile_model=True)
        tokens, masks = batches[-1]
        recorded = []
        for attempt in range(2):
            with torch.inference_mode():
                expected = agent.predict_batch(tokens, masks)
            expected = type(expected)(*(head.cpu() for head in expected))
            metrics = _compare(*_load_buffer(compiled, tokens, masks), expected, masks)
            recorded.append(dict(zip(("logits", "value", "argmax_equal"), metrics, strict=True)))
            threshold = 0.06 if args.amp else 1e-5
            if max(metrics[:2]) >= threshold:
                raise AssertionError(f"compiled inference exceeded its error tolerance: {metrics}")
            if attempt == 0:
                before = expected.value.clone()
                # Update the model's original parameters through the optimizer.
                model.train()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                optimizer.zero_grad(set_to_none=True)
                model(tokens.to(device), masks.to(device)).value.mean().backward()
                optimizer.step()
                model.eval()
            elif torch.equal(before, expected.value):
                raise AssertionError("test update did not move the eager prediction")
        report["compiled_before_and_after_update"] = recorded
    write_json(args.output_dir / "verification.json", report)
    print(report)


if __name__ == "__main__":
    main()
