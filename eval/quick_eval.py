"""Run paired policy games with a fixed seed and emit a JSON report."""

import argparse
import json
import sys
from pathlib import Path
from random import Random
from time import perf_counter_ns
from typing import Callable

if __package__ in (None, ""):
    # Permit both `python eval/quick_eval.py` and `python -m eval.quick_eval`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import Agent, GreedyAgent, RandomAgent
from engine import Catalog, Rules, WorldState
from engine.catalog_cli import add_catalog_args, load_catalog
from features.entities import extract_features

MAX_STEPS_PER_GAME = 2048
AgentFactory = Callable[[int], Agent]


def quick_eval(
    catalog: Catalog, games: int = 200, seed: int = 42, *,
    contender: AgentFactory = lambda seed: GreedyAgent(), opponent: AgentFactory = RandomAgent,
    names: tuple[str, str] = ("greedy", "random"),
) -> dict:
    if games < 2 or games % 2:
        raise ValueError("paired evaluation needs a positive even number of games")
    random = Random(seed)
    results = [dict(wins=0, losses=0, draws=0, games=0) for _ in range(2)]
    first, second = names
    if first == second:
        raise ValueError("paired policies need distinct report names")
    scores = {first: 0, second: 0}
    turns = 0
    steps = 0
    engine_ns = 0
    policy_ns = 0
    for _ in range(games // 2):
        board_seed, policy_seed = random.getrandbits(64), random.getrandbits(64)
        for contender_seat in range(2):
            world = WorldState.new(catalog, seed=board_seed)
            policies = [contender(policy_seed), opponent(policy_seed)]
            if contender_seat:
                policies.reverse()
            for _ in range(MAX_STEPS_PER_GAME):
                actor = world.active_player
                start = perf_counter_ns()
                mask = world.legal_mask()
                obs = world.get_observation(actor)
                ready = perf_counter_ns()
                action = policies[actor].select_action(obs, mask)
                selected = perf_counter_ns()
                world.step(action)
                engine_ns += (ready - start) + (perf_counter_ns() - selected)
                policy_ns += selected - ready
                steps += 1
                if world.winners is not None:
                    break
            else:
                raise RuntimeError(
                    f"game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={board_seed}, contender seat={contender_seat}"
                )

            seat = results[contender_seat]
            seat["games"] += 1
            outcome = "draws" if not world.winners else "wins" if contender_seat in world.winners else "losses"
            seat[outcome] += 1
            scores[first] += world.players[contender_seat].score
            scores[second] += world.players[1 - contender_seat].score
            turns += world.turn

    wins = sum(seat["wins"] for seat in results)
    draws = sum(seat["draws"] for seat in results)
    return {
        "seed": seed, "games": games,
        f"{first}_wins": wins, f"{second}_wins": games - wins - draws, "draws": draws,
        f"{first}_win_rate": wins / games, f"{second}_win_rate": (games - wins - draws) / games,
        f"{first}_by_seat": {"first": results[0], "second": results[1]},
        "average_scores": {name: points / games for name, points in scores.items()},
        "average_turns": turns / games, "micro_steps": steps,
        "engine_ms_per_step": engine_ns / steps / 1e6,
        "engine_steps_per_second": steps * 1e9 / engine_ns,
        "policy_ms_per_step": policy_ns / steps / 1e6,
    }


def benchmark_features(catalog: Catalog, seed: int, samples: int) -> dict:
    world = WorldState.new(catalog, seed=seed, rules=Rules())
    baseline = GreedyAgent()
    elapsed = 0
    for sample in range(samples):
        if world.winners is not None:
            world = WorldState.new(catalog, seed=seed + sample)
        obs = world.get_observation(world.active_player)
        start = perf_counter_ns()
        extract_features(obs)
        elapsed += perf_counter_ns() - start
        world.step(baseline.select_action(obs, world.legal_mask()))
    return {"feature_samples": samples, "feature_ms_per_step": elapsed / samples / 1e6}


def _policy_factory(name: str, checkpoint: Path | None, args: argparse.Namespace, parser: argparse.ArgumentParser):
    if name in ("random", "greedy"):
        if checkpoint is not None:
            parser.error(f"{name} does not take a checkpoint")
        return RandomAgent if name == "random" else lambda seed: GreedyAgent()
    if checkpoint is None:
        parser.error(f"{name} requires a checkpoint")

    import torch

    from agents.neural import NeuralAgent
    from nn.checkpoints import load_checkpoint

    torch.set_num_threads(args.threads)
    model, _ = load_checkpoint(checkpoint, args.device)
    if model.config.architecture != name:
        parser.error(f"{checkpoint} is {model.config.architecture}, expected {name}")
    return lambda seed: NeuralAgent(model, temperature=args.temperature, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-samples", type=int, default=0)
    parser.add_argument("--output", type=Path)
    policies = ("random", "greedy", "mlp", "entity_attention")
    parser.add_argument("--agent-a", choices=policies, default="greedy")
    parser.add_argument("--agent-b", choices=policies, default="random")
    parser.add_argument("--checkpoint-a", type=Path)
    parser.add_argument("--checkpoint-b", type=Path)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.feature_samples < 0:
        parser.error("--feature-samples must be >= 0")
    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number")
    if args.threads < 1:
        parser.error("--threads must be positive")
    catalog, source = load_catalog(args, parser)
    contender = _policy_factory(args.agent_a, args.checkpoint_a, args, parser)
    opponent = _policy_factory(args.agent_b, args.checkpoint_b, args, parser)
    names = (args.agent_a, args.agent_b)
    if names[0] == names[1]:
        names = (f"{names[0]}_a", f"{names[1]}_b")
    report = quick_eval(catalog, args.games, args.seed, contender=contender, opponent=opponent, names=names)
    report["catalog"] = source
    if args.feature_samples:
        report.update(benchmark_features(catalog, args.seed, args.feature_samples))
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
