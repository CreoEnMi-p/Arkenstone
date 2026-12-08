"""Measure feature memoization and default model forwards on the same observations."""

import argparse
from time import perf_counter
from unittest.mock import patch

import torch

from agents import GreedyAgent
from engine import Catalog, WorldState
from engine.catalog_cli import load_catalog
from features import acquisition, entities
from nn.encoding import encode_observation
from nn.models import ARCHITECTURES, ModelConfig, build_model

from .common import add_runtime_args, configure_runtime, write_json


def _observations(catalog: Catalog, seed: int, count: int) -> list:
    world = WorldState.new(catalog, seed=seed)
    greedy = GreedyAgent()
    samples = []
    for index in range(count):
        if world.winners is not None:
            world = WorldState.new(catalog, seed=seed + index)
        obs, mask = world.get_observation(world.active_player), world.legal_mask()
        samples.append((obs, mask))
        world.step(greedy.select_action(obs, mask))
    return samples


def feature_comparison(samples: list) -> dict:
    first, second = acquisition._collection_turns, entities._second_leg_times
    first.cache_clear()
    second.cache_clear()

    def encode_all():
        start = perf_counter()
        encoded = [encode_observation(obs, mask, use_domain_physics=True)[0] for obs, mask in samples]
        return encoded, perf_counter() - start

    with patch.object(acquisition, "_collection_turns", first.__wrapped__), patch.object(entities, "_second_leg_times", second.__wrapped__):
        before, before_time = encode_all()
    after, after_time = encode_all()
    if any(not torch.equal(a, b) for a, b in zip(before, after)):
        raise RuntimeError("memoization changed encoded features")
    return {"samples": len(samples), "uncached_steps_per_sec": len(samples) / before_time,
            "cached_steps_per_sec": len(samples) / after_time, "speedup": before_time / after_time,
            "card_cache": first.cache_info()._asdict(), "second_leg_cache": second.cache_info()._asdict()}


@torch.inference_mode()
def model_metrics(sample, device: torch.device, forwards: int, amp: bool) -> dict:
    result = {}
    for architecture in ARCHITECTURES:
        config = ModelConfig(architecture)
        model = build_model(config).eval().to(device)
        tokens, legal = encode_observation(*sample, use_domain_physics=config.physics_enabled,
                                           color_entities=config.color_entities)
        inputs = (tokens.unsqueeze(0).to(device), legal.unsqueeze(0).to(device))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            for _ in range(20):
                model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            for _ in range(forwards):
                model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
        result[architecture] = {"parameters": sum(param.numel() for param in model.parameters()),
                                "forward_ms_per_step": elapsed * 1000 / forwards}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--feature-samples", type=int, default=500)
    parser.add_argument("--forwards", type=int, default=500)
    args = parser.parse_args()
    if min(args.feature_samples, args.forwards) < 1:
        parser.error("benchmark counts must be positive")
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    samples = _observations(catalog, args.seed, args.feature_samples)
    report = {"catalog": source, "device": str(device), "threads": args.threads,
              "encoding": feature_comparison(samples),
              "models": model_metrics(samples[0], device, args.forwards, args.amp)}
    write_json(args.output_dir / "benchmark.json", report)
    print(report)


if __name__ == "__main__":
    main()
