
"""Profile a Gumbel-AZ run and summarize its steady-state pipeline stages.

Pass the training options after --. Use a fresh output directory for each
configuration, with the same catalog, checkpoint, seeds and search budget.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .common import write_json


def summarize(waves):
    timings = Counter()
    for wave in waves:
        timings.update(wave["profile_ns"])
    games, positions, simulations = (sum(wave[key] for wave in waves)
                                     for key in ("games", "positions", "simulations"))
    elapsed = sum(wave["pipeline_seconds"] for wave in waves)
    stage_ns = {
        "rust_mcts_encode": timings["pool_prepare_wall"] + timings["pool_submit_wall"],
        "h2d": timings["pool_h2d"], "forward": timings["pool_forward"], "d2h": timings["pool_d2h"],
        "adamw_backward": timings["adamw_backward"],
    }
    # Stage times are durations in their own stream or CPU thread. Stages
    # overlap and must not be added to estimate wall-clock utilization.
    batches = sum(wave["inference_batches"] for wave in waves)
    updates = sum(wave["optimizer_steps"] for wave in waves)
    return {
        "games": games, "positions": positions, "simulations": simulations, "seconds": elapsed,
        "positions_per_second": positions / elapsed, "simulations_per_second": simulations / elapsed,
        "games_per_minute": 60 * games / elapsed, "optimizer_steps": updates, "inference_batches": batches,
        "stage_ms_per_wave": {key: value / (1e6 * len(waves)) for key, value in stage_ns.items()},
        "stage_us_per_call": {key: value / (1000 * max(1, updates if key == "adamw_backward" else batches))
                              for key, value in stage_ns.items()},
        "learner_tail_seconds": sum(wave["learner_tail_seconds"] for wave in waves),
        "peak_cuda_bytes": max(wave["cuda_peak_reserved_bytes"] for wave in waves),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-waves", type=int, default=1)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("training", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    if options.warmup_waves < 0:
        parser.error("--warmup-waves must be nonnegative")
    training = options.training[1:] if options.training[:1] == ["--"] else options.training
    if any(option == "--output-dir" or option.startswith("--output-dir=") for option in training):
        parser.error("set --output-dir on the benchmark command before --")
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "train.gumbel_az", *training,
               "--profile", "--output-dir", str(output)]
    if options.trace:
        command.extend(("--profile-trace", str(output / "torch-trace.json")))
    monitor = None
    executable = shutil.which("nvidia-smi")
    with (output / "dmon.txt").open("w") as log:
        try:
            if executable:
                monitor = subprocess.Popen([executable, "dmon", "-s", "pucm", "-d", "1", "-o", "DT"],
                                           stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            subprocess.run(command, check=True)
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
    with (output / "gumbel_az.json").open(encoding="utf-8") as data:
        report = json.load(data)
    waves = report["waves"][options.warmup_waves:]
    if not waves or any(not row.get("inference_batches") for row in waves):
        parser.error("record at least one measured CUDA continuous wave after warmup")
    result = summarize(waves)
    write_json(output / "profile.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
