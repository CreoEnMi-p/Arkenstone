"""Measure native collection with a frozen checkpoint and a standard catalog."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from agents.neural import NeuralAgent
from engine.catalog_cli import load_catalog
from engine.native import NativeBackend, load_native
from nn.checkpoints import load_checkpoint
from nn.native_inference import LeafEvaluator, NativeEvaluator
from search.cli import add_search_tuning_args
from search.gumbel import SearchConfig

from .common import add_runtime_args, argument_metadata, configure_runtime, write_json
from .continuous import self_play_pool
from .gumbel_az import _collect, _game_specs
from .parallel import NativeGames
from .replay import ReplayRing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_search_tuning_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games", dest="games_per_wave", type=int, default=256)
    parser.add_argument("--warmup-games", type=int, default=16)
    parser.add_argument("--pool-slots", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--rust-threads", type=int, default=8)
    parser.add_argument("--inference-batch", type=int, default=256)
    parser.add_argument("--wave-samples", type=int, default=1)
    parser.add_argument("--fast-simulations", type=int, default=16)
    parser.add_argument("--deep-simulations", type=int, default=128)
    parser.add_argument("--deep-fraction", type=float, default=0.25)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--unpadding", action="store_true")
    parser.add_argument("--endgame", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-every", type=int, default=250)
    args = parser.parse_args(argv)
    if min(args.games_per_wave, args.num_workers, args.rust_threads, args.inference_batch,
           args.fast_simulations, args.deep_simulations, args.wave_samples, args.report_every) < 1:
        parser.error("game, worker, batch and simulation counts must be positive")
    if min(args.pool_slots, args.warmup_games) < 0 or not 0 <= args.deep_fraction <= 1:
        parser.error("invalid pool size, warmup count or deep fraction")
    if args.cards is None or args.nobles is None:
        parser.error("the benchmark requires the standard catalog")
    args.standard_counts = True
    args.double_buffer = False
    args.profile = False
    catalog, source = load_catalog(args, parser)
    device = configure_runtime(args, parser)
    model, _ = load_checkpoint(args.checkpoint, device)
    if model.config.plan is not None:
        parser.error("native collection does not support plan tokens")
    native = load_native("rust", color_entities=model.config.color_entities)
    if not hasattr(native, "SelfPlayPool"):
        parser.error("rebuild the Rust extension for this benchmark")
    backend = NativeBackend(native, catalog, args.rust_threads)
    agent = NeuralAgent(model, amp=args.amp)
    search = SearchConfig(args.deep_simulations, gumbel_scale=1.0, candidates=args.candidates,
                          c_scale=args.c_scale, auto_candidates=args.auto_candidates,
                          determinization_pool=args.determinization_pool)
    try:
        import psutil
    except ImportError:
        parser.error("install psutil to measure process memory")
    process = psutil.Process()
    high_rss = 0
    counts = Counter()
    memory = []

    def sample_memory():
        nonlocal high_rss
        sample = process.memory_info()
        high_rss = max(high_rss, getattr(sample, "peak_wset", sample.rss))
        return {"rss_bytes": sample.rss, **({"cuda_reserved_bytes": torch.cuda.memory_reserved(device)}
                                           if device.type == "cuda" else {})}

    def completed(_index, _positions, _blob):
        counts["games"] += 1
        if counts["games"] % args.report_every == 0:
            sample = {"games": counts["games"], **sample_memory()}
            memory.append(sample)
            print(sample, flush=True)

    runtime = LeafEvaluator(agent, args.inference_batch, compile_model=args.compile, unpadding=args.unpadding)         if args.pool_slots or args.compile or args.unpadding else None

    scorer = NativeEvaluator(agent, leaf_runtime=runtime) if not args.pool_slots else None

    def run(games, seed, *, measured):
        settings = argparse.Namespace(**vars(args))
        settings.games_per_wave = games
        rng = Random(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        with ReplayRing(8192) as replay:
            if args.pool_slots:
                result = self_play_pool(backend, runtime, _game_specs(settings, rng), settings, search, replay,
                                        on_game=completed if measured else None)
            else:
                with NativeGames(backend, args.num_workers, physics=model.config.physics_enabled,
                                 color_entities=model.config.color_entities) as pool:
                    episodes, result = _collect(pool, model, settings, search, rng, evaluator=scorer)
                    for episode in episodes:
                        replay.append(*episode)
        elapsed = perf_counter() - started
        result.update(seconds=elapsed, games_per_second=result["games"] / elapsed,
                      games_per_minute=60 * result["games"] / elapsed,
                      positions_per_second=result["positions"] / elapsed,
                      simulations_per_second=result["simulations"] / elapsed)
        if device.type == "cuda":
            result["peak_cuda_bytes"] = torch.cuda.max_memory_reserved(device)
        return result

    if args.warmup_games:
        run(args.warmup_games, args.seed ^ 0x974DA23, measured=False)
    start = sample_memory()
    result = run(args.games_per_wave, args.seed, measured=True)
    end = sample_memory()
    result.update(memory_start=start, memory_end=end, peak_rss_bytes=high_rss, memory_samples=memory)
    report = {"config": argument_metadata(args, source, device), "collection": result}
    write_json(args.output_dir / "collection.json", report)
    print(result, flush=True)
    if result["games"] != args.games_per_wave:
        raise RuntimeError("some benchmark games failed to finish")


if __name__ == "__main__":
    main()
