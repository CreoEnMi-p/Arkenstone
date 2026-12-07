"""Run a small CPU BC → PPO → paired evaluation pipeline."""

import argparse
from pathlib import Path

from agents import GreedyAgent, RandomAgent
from agents.neural import NeuralAgent
from engine.catalog_cli import add_catalog_args, load_catalog
from eval.quick_eval import quick_eval
from nn.checkpoints import load_checkpoint
from nn.models import ARCHITECTURES

from . import bc, ppo
from .common import write_json


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=ARCHITECTURES, default="entity_attention")
    parser.add_argument("--domain-physics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-games", type=int, default=2)
    args = parser.parse_args(argv)
    if args.eval_games < 2 or args.eval_games % 2:
        parser.error("paired evaluation requires a positive even game count")
    catalog, source = load_catalog(args, parser)

    common = ["--smoke", "--device", "cpu", "--seed", str(args.seed), "--threads", str(args.threads),
              "--output-dir", str(args.output_dir)]
    if args.cards is not None:
        common.extend(("--cards", str(args.cards), "--nobles", str(args.nobles)))
    if args.standard_counts:
        common.append("--standard-counts")
    physics = "--domain-physics" if args.domain_physics else "--no-domain-physics"
    bc.main([*common, "--arch", args.arch, physics])
    ppo.main([*common, "--checkpoint", str(args.output_dir / "bc.pt")])

    model, metadata = load_checkpoint(args.output_dir / "best.pt")

    def contender(seed: int) -> NeuralAgent:
        return NeuralAgent(model, temperature=1.0, seed=seed)

    results = {"catalog": source, "checkpoint": "best.pt", "training_update": metadata["training"]["update"]}
    for name, opponent in (("random", RandomAgent), ("greedy", lambda seed: GreedyAgent())):
        results[name] = quick_eval(catalog, args.eval_games, args.seed, contender=contender,
                                   opponent=opponent, names=(args.arch, name))
    write_json(args.output_dir / "quick-eval.json", results)
    print(f"Wrote {args.output_dir / 'quick-eval.json'}", flush=True)


if __name__ == "__main__":
    main()
