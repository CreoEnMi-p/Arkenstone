"""Run the Phase 1 internal benchmark under Arkenstone's standard rules."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

from eval.quick_eval import quick_eval


def summarize_pairs(games, s_per_turn, *, bootstrap_seed=4009):
    if not games or len(games) % 2:
        raise ValueError("expected completed seat-swapped pairs")
    pair_points = []
    counts = Counter(game["outcome"] for game in games)
    rates = {"wins": 1.0, "losses": 0.0, "draws": 0.5, "deadlocks": 0.5}
    seeds = set()
    for first, second in zip(games[::2], games[1::2], strict=True):
        seed = first["board_seed"]
        if (seed != second["board_seed"] or seed in seeds
                or (first["contender_seat"], second["contender_seat"]) != (0, 1)):
            raise ValueError("invalid seat swap or repeated board seed")
        seeds.add(seed)
        pair_points.append((rates[first["outcome"]] + rates[second["outcome"]]) / 2)
    rng = Random(bootstrap_seed)
    boot = sorted(fmean(rng.choices(pair_points, k=len(pair_points))) for _ in range(10_000))
    player_turns = {
        role: [(game["turns"] + 1 - (game["contender_seat"] ^ side)) // 2 for game in games]
        for side, role in enumerate(("contender", "opponent"))
    }
    return {
        "pairs": len(pair_points),
        **{key: counts[key] for key in rates},
        "win_rate": counts["wins"] / len(games),
        "score_rate": fmean(pair_points),
        "score_rate_paired_ci95": [boot[250], boot[9749]],
        "bootstrap_seed": bootstrap_seed,
        "mean_player_turns": {role: fmean(turns) for role, turns in player_turns.items()},
        "player_turns": {role: {"min": min(turns), "median": median(turns), "max": max(turns)}
                         for role, turns in player_turns.items()},
        "mean_score_diff": fmean(game["score_diff"] for game in games),
        "s_per_turn": s_per_turn,
    }


def main(argv=None):
    import torch

    from agents import GreedyAgent
    from agents.hybrid import HybridAgent
    from agents.neural import NeuralAgent
    from engine import Catalog
    from engine.native import NativeBackend, load_native
    from nn.checkpoints import load_checkpoint
    from search.gumbel import SearchConfig

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "previous", "cards", "nobles", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=40091209)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--parallel-games", type=int, default=100)
    parser.add_argument("--rust-threads", type=int, default=12)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args(argv)
    if min(args.pairs, args.parallel_games, args.rust_threads) < 1:
        parser.error("pairs, parallel games and threads must be positive")
    if args.device != "cuda" and (args.amp or args.compile):
        parser.error("--amp and --compile require CUDA")

    torch.set_num_threads(1)
    catalog = Catalog.load(args.cards, args.nobles)
    catalog.validate_standard_counts()
    native = load_native("rust", color_entities=True)
    backend = NativeBackend(native, catalog, args.rust_threads)
    final_model, _ = load_checkpoint(args.checkpoint, args.device)
    previous_model, _ = load_checkpoint(args.previous, args.device)
    final_search = SearchConfig(64, determinization_pool=4)
    previous_search = SearchConfig(64)

    def factory(model, search):
        return lambda seed: HybridAgent(NeuralAgent(model, amp=args.amp), seed=seed, mode="always",
                                        endgame=False, search=search, wave_samples=1)

    contender = factory(final_model, final_search)
    report = {
        "rules": "Arkenstone standard, two players",
        "seed": args.seed, "parallel_games": args.parallel_games, "rust_threads": args.rust_threads,
        "device": args.device, "amp": args.amp, "compile": args.compile, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "checkpoints": {key: {"file": getattr(args, key).name, "sha256": sha256(getattr(args, key).read_bytes()).hexdigest()}
                        for key in ("checkpoint", "previous")},
        "catalog_sha256": {key: sha256(getattr(args, key).read_bytes()).hexdigest() for key in ("cards", "nobles")},
        "contender_search": asdict(final_search), "opponents": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluators = {}
    for name, opponent, search in (
        ("greedy", lambda _: GreedyAgent(), None),
        ("wave-0100", factory(previous_model, previous_search), previous_search),
    ):
        options = dict(contender=contender, opponent=opponent, names=("contender", "opponent"),
                       backend=backend, parallel_games=args.parallel_games, compile_model=args.compile,
                       evaluator_cache=evaluators)
        quick_eval(catalog, 2, args.seed ^ 0x974DA23, **options)
        print(f"{name}: running {args.pairs} pairs", flush=True)
        result = quick_eval(catalog, 2 * args.pairs, args.seed, **options)
        games = result["game_results"]
        for game in games:
            if max(game["scores"]) < 15:
                game["outcome"] = "deadlocks"
        latency = {role: result["policy_metrics"][role]["policy_s_per_turn"]
                   for role in ("contender", "opponent")}
        summary = summarize_pairs(games, latency)
        report["opponents"][name] = {"search": None if search is None else asdict(search),
                                     **summary, "games": games}
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{name}: {summary['wins']}-{summary['losses']}-{summary['draws']}-{summary['deadlocks']}", flush=True)


if __name__ == "__main__":
    main()
