"""Compare search changes on independent, seat-swapped seeds with a frozen checkpoint."""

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
ISSUE38_ARMS = {
    "control": {},
    "world_pool_4": {"determinization_pool": 4},
    "world_pool_8": {"determinization_pool": 8},
    "world_pool_16": {"determinization_pool": 16},
    "q_scale": {"c_scale": 0.2},
    "progressive_widening": {"progressive_widening": True},
    "tree_reuse": {"tree_reuse": True},
    "endgame_solver": {"endgame_solver": True},
    "combined": {"determinization_pool": 8, "c_scale": 0.2, "progressive_widening": True,
                 "tree_reuse": True, "endgame_solver": True},
}
OUTCOME_POINTS = {"losses": 0, "draws": 1, "wins": 2}
P0 = 0.5
P1 = 1 / (1 + 10 ** (-15 / 400))
ALPHA = BETA = 0.05


def _pair_log_ratio(points: int, p0=P0, p1=P1) -> float:
    # Interpolate the Bernoulli likelihood ratio between all-loss and
    # all-win pairs. Each pair is one bounded score, including draws.
    return log1p((p1 - p0) * (points / 4 - p0) / (p0 * (1 - p0)))


def _paired_p_value(bins):
    # Under label exchange, each nonzero paired advantage has an independent
    # sign. Count the exact one-sided tail without resampling games.
    totals = Counter({0: 1})
    observed = sum((points - 2) * count for points, count in enumerate(bins))
    for magnitude in (1, 2):
        for _ in range(bins[2 - magnitude] + bins[2 + magnitude]):
            following = Counter()
            for score, count in totals.items():
                following[score - magnitude] += count
                following[score + magnitude] += count
            totals = following
    return sum(count for score, count in totals.items() if score >= observed) / sum(totals.values())


def _holm(arms):
    ordered = sorted((row["p_value"], name) for name, row in arms.items() if name != "control")
    adjusted = 0.0
    for index, (p_value, name) in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - index) * p_value))
        arms[name]["holm_p_value"] = adjusted
        arms[name]["status"] = "significant_gain" if adjusted <= ALPHA else "inconclusive"


def _run_arm(catalog, model, backend, args, baseline, arm, seed, checkpoint_report, evaluator_cache):
    def factory(config, wave_samples=1):
        def create(policy_seed):
            return HybridAgent(NeuralAgent(model, amp=args.amp), seed=policy_seed, mode="always",
                               endgame=False, search=config, wave_samples=wave_samples)
        return create

    fixed = args.suite == "issue38"
    if fixed and arm == "progressive_widening":
        baseline = replace(baseline, determinization_pool=8)
    settings = ISSUE38_ARMS if fixed else ARMS
    experiment = replace(baseline, **settings.get(arm, {}))
    wave_samples = args.wave_samples if arm == "wave_compaction" else 1
    elo = (-5.0, 0.0) if arm == "wave_compaction" else (0.0, 15.0)
    p0, p1 = (1 / (1 + 10 ** (-rating / 400)) for rating in elo)
    contender, opponent = factory(experiment, wave_samples), factory(baseline)
    options = dict(contender=contender, opponent=opponent, names=("experiment", "baseline"),
                   backend=backend, parallel_games=args.parallel_games, compile_model=args.compile,
                   inference_batch=args.inference_batch, evaluator_cache=evaluator_cache)
    if fixed and not evaluator_cache:
        # Exclude the evaluator setup and any compiler warmup from the timings.
        quick_eval(catalog, 2, seed ^ 0x974DA23, **options)
    rng = Random(seed)
    results = []
    outcomes = Counter()
    counts = {"experiment": Counter(), "baseline": Counter()}
    bins = [0] * 5
    llr = 0.0
    status = "inconclusive"
    score_diff = 0
    turns = 0
    for offset in range(0, args.pairs, args.batch_pairs):
        batch_seed = rng.getrandbits(64)
        batch_pairs = min(args.batch_pairs, args.pairs - offset)
        arena = quick_eval(catalog, 2 * batch_pairs, batch_seed, **options)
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
            turns += sum(game["turns"] for game in games)
            for row in metrics:
                counts[row["policy"]].update({key: value for key, value in row.items()
                                              if key not in ("policy", "board_seed", "seat")})
            results.append({"batch_seed": batch_seed, "games": games, "telemetry": metrics, "llr": llr})
            if not fixed and llr >= log(1 / ALPHA):
                status = "accept_h1"
                break
            if not fixed and llr <= log(BETA):
                status = "accept_h0"
                break
        total = 2 * len(results)
        checkpoint_report({
            "seed": seed, "search": asdict(experiment), "baseline_search": asdict(baseline),
            "pairs": len(results),
            "wave_samples": wave_samples, "elo_hypotheses": elo,
            "wins": outcomes["wins"], "losses": outcomes["losses"], "draws": outcomes["draws"],
            "win_rate": outcomes["wins"] / total,
            "score_rate": (outcomes["wins"] + 0.5 * outcomes["draws"]) / total,
            "mean_score_diff": score_diff / total,
            "mean_depth": {name: row["search_depth_sum"] / max(1, row["search_simulations"])
                           for name, row in counts.items()},
            "mean_player_turns": turns / (2 * total),
            "s_per_turn": {name: row["policy_ns"] / max(1, row["player_turns"]) / 1e9
                           for name, row in counts.items()},
            "tree_reuse_hits": counts["experiment"]["tree_reuse_hits"],
            "tree_reuse_searches": counts["experiment"]["tree_reuse_searches"],
            "endgame_trigger_rate": counts["experiment"]["endgame"] / max(1, counts["experiment"]["decisions"]),
            "endgame_override_rate": counts["experiment"]["endgame_override"] / max(1, counts["experiment"]["decisions"]),
            "endgame_tactics": {key.removeprefix("tactic:"): count for key, count in counts["experiment"].items()
                               if key.startswith("tactic:")},
            "pair_score_histogram": bins, "llr": llr, "status": status, "results": results,
            **({"p_value": _paired_p_value(bins)} if fixed else {}),
        })
        progress = f"{arm}: {len(results)}/{args.pairs} pairs"
        print(progress if fixed else f"{progress}, LLR {llr:+.3f}, {status}", flush=True)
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
    parser.add_argument("--suite", choices=("original", "issue38"), default="original")
    parser.add_argument("--arm", choices=sorted(set(ARMS) | set(ISSUE38_ARMS) | {"wave_compaction"}),
                        help="Run a single treatment from the selected suite")
    parser.add_argument("--wave-samples", type=int, default=8, help="Parallel simulations for the wave_compaction arm")
    parser.add_argument("--compile", action="store_true", help="Compile leaf inference for both arms")
    parser.add_argument("--inference-batch", type=int, default=256, help="Static leaf batch size with --compile")
    args = parser.parse_args(argv)
    fixed = args.suite == "issue38"
    available = tuple(ISSUE38_ARMS) if fixed else (*ARMS, "wave_compaction")
    if args.arm is not None and args.arm not in available:
        parser.error("--arm is unavailable in the selected suite")
    if fixed and (args.pairs < 50 or args.simulations not in (64, 128)):
        parser.error("Issue #38 requires at least 50 pairs at 64 or 128 simulations")
    if min(args.simulations, args.pairs, args.batch_pairs, args.parallel_games, args.wave_samples, args.inference_batch) < 1:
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
    if fixed and (native is None or not hasattr(native.SearchBatch, "tuning")):
        parser.error("Issue #38 requires the rebuilt Rust backend")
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
        **({"paired_test": {"alternative": "gain", "alpha": ALPHA, "multiple_tests": "Holm"}} if fixed else
           {"sprt": {"elo": [-5, 0] if compact else [0, 15], "alpha": ALPHA, "beta": BETA,
                     "llr_bounds": [log(BETA), log(1 / ALPHA)]}}),
        "arms": {},
    }
    seeds = Random(args.seed)
    evaluator_cache = {}
    for arm in available if (fixed or compact) else ARMS:
        seed = seeds.getrandbits(64)
        if args.arm is not None and args.arm != arm:
            continue

        def save(result):
            report["arms"][arm] = result
            write_json(args.output_dir / "search-ablation.json", report)

        _run_arm(catalog, model, backend, args, baseline, arm, seed, save, evaluator_cache)
    if fixed and args.arm is None:
        _holm(report["arms"])
        write_json(args.output_dir / "search-ablation.json", report)


if __name__ == "__main__":
    main()
