"""Run paired greedy/random games with a fixed seed and emit a JSON report."""

import argparse
import json
import sys
from pathlib import Path
from random import Random
from time import perf_counter_ns

if __package__ in (None, ""):
    # Permit both `python eval/quick_eval.py` and `python -m eval.quick_eval`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import GreedyAgent, RandomAgent
from engine import Catalog, Rules, WorldState
from features.entities import extract_features

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
MAX_STEPS_PER_GAME = 2048


def quick_eval(catalog: Catalog, games: int = 200, seed: int = 42) -> dict:
    if games < 2 or games % 2:
        raise ValueError("paired evaluation needs a positive even number of games")
    random = Random(seed)
    results = [dict(wins=0, losses=0, draws=0, games=0) for _ in range(2)]
    scores = dict(greedy=0, random=0)
    turns = 0
    steps = 0
    engine_ns = 0
    policy_ns = 0
    for _ in range(games // 2):
        board_seed, policy_seed = random.getrandbits(64), random.getrandbits(64)
        for greedy_seat in range(2):
            world = WorldState.new(catalog, seed=board_seed)
            policies = [RandomAgent(policy_seed), RandomAgent(policy_seed)]
            policies[greedy_seat] = GreedyAgent()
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
                raise RuntimeError(f"game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={board_seed}, greedy seat={greedy_seat}")

            seat = results[greedy_seat]
            seat["games"] += 1
            outcome = "draws" if not world.winners else "wins" if greedy_seat in world.winners else "losses"
            seat[outcome] += 1
            scores["greedy"] += world.players[greedy_seat].score
            scores["random"] += world.players[1 - greedy_seat].score
            turns += world.turn

    wins = sum(seat["wins"] for seat in results)
    draws = sum(seat["draws"] for seat in results)
    return {
        "seed": seed, "games": games,
        "greedy_wins": wins, "random_wins": games - wins - draws, "draws": draws,
        "greedy_win_rate": wins / games, "random_win_rate": (games - wins - draws) / games,
        "greedy_by_seat": {"first": results[0], "second": results[1]},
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--nobles", type=Path)
    parser.add_argument("--standard-counts", action="store_true", help="Require 40/30/20 cards and ten nobles")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-samples", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.cards is None) != (args.nobles is None):
        parser.error("supply --cards and --nobles together")
    if args.feature_samples < 0:
        parser.error("--feature-samples must be >= 0")
    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number")
    try:
        catalog = Catalog.load(args.cards or FIXTURE_DIR / "cards.json", args.nobles or FIXTURE_DIR / "nobles.json")
        if args.standard_counts:
            catalog.validate_standard_counts()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = quick_eval(catalog, args.games, args.seed)
    report["catalog"] = "external" if args.cards is not None else "synthetic"
    if args.feature_samples:
        report.update(benchmark_features(catalog, args.seed, args.feature_samples))
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
