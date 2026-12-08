"""Compare independent stateless search changes with a frozen checkpoint."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from math import log, log1p
from pathlib import Path
from random import Random

from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent
from engine.catalog_cli import load_catalog
from engine.native import NativeBackend, add_backend_arg, load_native
from nn.checkpoints import load_checkpoint
from search.gumbel import SearchConfig
from train.common import add_runtime_args, argument_metadata, configure_runtime, write_json

from .quick_eval import quick_eval


ARMS = {
    "candidates": {"auto_candidates": True},
    "q_scale": {"c_scale": 0.2},
    "world_pool": {"determinization_pool": 8},
}
OUTCOME_POINTS = {"losses": 0, "draws": 1, "wins": 2}
P0 = 0.5
P1 = 1 / (1 + 10 ** (-15 / 400))
ALPHA = BETA = 0.05


def _pair_log_ratio(points: int, p0=P0, p1=P1) -> float:
    # Interpolate the Bernoulli likelihood ratio between all-loss and
    # all-win pairs. Each pair is one bounded score, including draws.
    return log1p((p1 - p0) * (points / 4 - p0) / (p0 * (1 - p0)))


def _run_arm(catalog, model, backend, args, baseline, arm, seed, checkpoint_report):
    def factory(config, wave_samples=1):
        def create(policy_seed):
            return HybridAgent(NeuralAgent(model, amp=args.amp), seed=policy_seed, mode="always",
                               endgame=False, search=config, wave_samples=wave_samples)
        return create

    experiment = replace(baseline, **ARMS.get(arm, {}))
    wave_samples = args.wave_samples if arm == "wave_compaction" else 1
    elo = (-5.0, 0.0) if arm == "wave_compaction" else (0.0, 15.0)
    p0, p1 = (1 / (1 + 10 ** (-rating / 400)) for rating in elo)
    contender, opponent = factory(experiment, wave_samples), factory(baseline)
    rng = Random(seed)
    results = []
    outcomes = Counter()
    counts = {"experiment": Counter(), "baseline": Counter()}
    bins = [0] * 5
    llr = 0.0
    status = "inconclusive"
    score_diff = 0
    for offset in range(0, args.pairs, args.batch_pairs):
        batch_seed = rng.getrandbits(64)
        batch_pairs = min(args.batch_pairs, args.pairs - offset)
        arena = quick_eval(catalog, 2 * batch_pairs, batch_seed, contender=contender, opponent=opponent,
                           names=("experiment", "baseline"), backend=backend, parallel_games=args.parallel_games,
                           compile_model=args.compile)
        telemetry = iter(arena["game_telemetry"])
        for first, second in zip(arena["game_results"][::2], arena["game_results"][1::2], strict=True):
            assert first["board_seed"] == second["board_seed"]
            assert (first["contender_seat"], second["contender_seat"]) == (0, 1)
            games = (first, second)
            metrics = [next(telemetry) for _ in range(4)]
            pair_points = sum(OUTCOME_POINTS[game["outcome"]] for game in games)
            bins[pair_points] += 1
            llr += _pair_log_ratio(pair_points, p0, p1)
            outcomes.update(game["outcome"] for game in games)
            score_diff += sum(game["score_diff"] for game in games)
            for row in metrics:
                counts[row["policy"]].update({key: row.get(key, 0)
                                              for key in ("search_depth_sum", "search_simulations")})
            results.append({"batch_seed": batch_seed, "games": games, "telemetry": metrics, "llr": llr})
            if llr >= log(1 / ALPHA):
                status = "accept_h1"
                break
            if llr <= log(BETA):
                status = "accept_h0"
                break
        total = 2 * len(results)
        checkpoint_report({
            "seed": seed, "search": asdict(experiment), "pairs": len(results),
            "wave_samples": wave_samples, "elo_hypotheses": elo,
            "wins": outcomes["wins"], "losses": outcomes["losses"], "draws": outcomes["draws"],
            "win_rate": outcomes["wins"] / total,
            "score_rate": (outcomes["wins"] + 0.5 * outcomes["draws"]) / total,
            "mean_score_diff": score_diff / total,
            "mean_depth": {name: row["search_depth_sum"] / max(1, row["search_simulations"])
                           for name, row in counts.items()},
            "pair_score_histogram": bins, "llr": llr, "status": status, "results": results,
        })
        print(f"{arm}: {len(results)}/{args.pairs} pairs, LLR {llr:+.3f}, {status}", flush=True)
        if status != "inconclusive":
            break


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_backend_arg(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--pairs", type=int, default=128, help="Maximum independent board pairs per arm")
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--parallel-games", type=int, default=64)
    parser.add_argument("--arm", choices=(*ARMS, "wave_compaction"), help="Run only one treatment against the shared baseline")
    parser.add_argument("--wave-samples", type=int, default=8, help="Parallel simulations for the wave_compaction arm")
    parser.add_argument("--compile", action="store_true", help="Compile leaf inference for both arms")
    args = parser.parse_args(argv)
    if min(args.simulations, args.pairs, args.batch_pairs, args.parallel_games, args.wave_samples) < 1:
        parser.error("search, pair and parallel game counts must be positive")
    if args.rust_threads is not None and args.rust_threads < 1:
        parser.error("--rust-threads must be positive")
    if args.cards is None or args.nobles is None:
        parser.error("the ablation requires an external standard catalog")
    args.standard_counts = True
    catalog, source = load_catalog(args, parser)
    device = configure_runtime(args, parser)
    try:
        model, _ = load_checkpoint(args.checkpoint, device)
        native = load_native(args.backend, color_entities=model.config.color_entities)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    if (args.arm == "wave_compaction" or args.compile) and (native is None or not hasattr(native, "SelfPlayPool")):
        parser.error("wave compaction and compilation require a rebuilt Rust backend")
    if args.compile and device.type != "cuda":
        parser.error("--compile requires CUDA")
    if native is not None and model.config.plan is not None:
        parser.error("pass --backend python to evaluate a checkpoint with plan encoding")
    backend = None if native is None else NativeBackend(native, catalog, args.rust_threads)

    compact = args.arm == "wave_compaction"
    baseline = SearchConfig(args.simulations, c_scale=1.0, auto_candidates=compact, determinization_pool=0)
    report = {
        "runtime": argument_metadata(args, source, device), "backend": "rust" if native else "python",
        "baseline": asdict(baseline),
        "sha256": {key: sha256(getattr(args, key).read_bytes()).hexdigest()
                   for key in ("checkpoint", "cards", "nobles")},
        "sprt": {"elo": [-5, 0] if compact else [0, 15], "alpha": ALPHA, "beta": BETA, "llr_bounds": [log(BETA), log(1 / ALPHA)]},
        "arms": {},
    }
    seeds = Random(args.seed)
    for arm in (*ARMS, "wave_compaction") if compact else ARMS:
        seed = seeds.getrandbits(64)
        if args.arm is not None and args.arm != arm:
            continue

        def save(result):
            report["arms"][arm] = result
            write_json(args.output_dir / "search-ablation.json", report)

        _run_arm(catalog, model, backend, args, baseline, arm, seed, save)


if __name__ == "__main__":
    main()
