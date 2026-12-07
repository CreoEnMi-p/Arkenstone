"""CPU smoke test for the PPO → distillation → hybrid evaluation path."""

import argparse
from pathlib import Path

from agents import GreedyAgent
from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent
from engine.catalog_cli import add_catalog_args, load_catalog
from eval.quick_eval import quick_eval
from nn.checkpoints import load_checkpoint
from search.gumbel import SearchConfig

from . import bc, distill, ppo
from .common import write_json


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    catalog, source = load_catalog(args, parser)
    common = ["--smoke", "--device", "cpu", "--seed", str(args.seed), "--output-dir", str(args.output_dir)]
    if args.cards is not None:
        common.extend(("--cards", str(args.cards), "--nobles", str(args.nobles)))
    if args.standard_counts:
        common.append("--standard-counts")
    bc.main([*common, "--arch", "entity_attention"])
    ppo.main([*common, "--checkpoint", str(args.output_dir / "bc.pt"), "--num-workers", "2",
              "--critic-warmup-updates", "1", "--lr-schedule", "cosine", "--target-kl", "0.02"])
    distill.main([*common, "--checkpoint", str(args.output_dir / "best.pt"), "--num-workers", "2"])
    model, _ = load_checkpoint(args.output_dir / "distilled.pt")

    def contender(seed):
        return HybridAgent(NeuralAgent(model, seed=seed, temperature=1), seed=seed, mode="always",
                           search=SearchConfig(simulations=2, depth=1))

    report = quick_eval(catalog, 2, args.seed, contender=contender, opponent=lambda seed: GreedyAgent(),
                        names=("hybrid", "greedy"))
    write_json(args.output_dir / "hybrid-eval.json", {"catalog": source, **report})


if __name__ == "__main__":
    main()
