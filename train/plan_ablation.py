"""Compare plan representations and search on identical Gumbel-AZ replay."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent
from engine.catalog_cli import load_catalog
from eval.quick_eval import quick_eval
from features.plans import PlanConfig
from nn.checkpoints import load_checkpoint, save_checkpoint, with_plans
from search.gumbel import SearchConfig

from .common import add_runtime_args, configure_runtime, write_json
from .gumbel_az import _collect, _update
from .parallel import ParallelGames
from .replay import ReplayRing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-games", type=int, default=8)
    parser.add_argument("--eval-games", type=int, default=8)
    parser.add_argument("--eval-seed", type=int, default=140958)
    parser.add_argument("--simulations", type=int, default=8)
    parser.add_argument("--plan-cards", type=int, choices=range(3, 6), default=3)
    parser.add_argument("--plan-beam", type=int, default=3)
    parser.add_argument("--plan-prior-weight", type=float, default=0.75,
                        help="Deprecated static search-prior experiment under comparison")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--optimizer-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if min(args.train_games, args.eval_games, args.workers, args.optimizer_steps, args.batch_size) < 1:
        parser.error("game counts, workers and optimizer budgets must be positive")
    if args.eval_games % 2 or args.seed == args.eval_seed:
        parser.error("evaluation needs paired games and an independent seed")
    if args.cards is None or args.nobles is None:
        parser.error("the ablation requires an external standard catalog")
    args.standard_counts = True
    catalog, _ = load_catalog(args, parser)
    device = configure_runtime(args, parser)
    try:
        plans = PlanConfig(args.plan_cards, args.plan_beam)
        teacher_search = SearchConfig(args.simulations, gumbel_scale=1)
        guided_search = SearchConfig(args.simulations, plan_prior_weight=args.plan_prior_weight)
    except ValueError as error:
        parser.error(str(error))
    initial, _ = load_checkpoint(args.checkpoint, device)
    if initial.config.architecture != "entity_attention" or initial.config.plan is not None:
        parser.error("the ablation starts from an Entity-Attention checkpoint without plans")

    # The teacher uses the original entity rows. Store the augmented inputs
    # alongside the same observations for every arm, including the baseline.
    args.games_per_wave = args.train_games
    args.fast_simulations = args.simulations
    args.deep_fraction = 1.0
    args.endgame = False
    args.double_buffer = False
    with ParallelGames(catalog, min(args.workers, args.train_games), physics=initial.config.physics_enabled,
                       include_observations=True, plan=plans) as pool:
        episodes, collection = _collect(pool, initial, args, teacher_search, Random(args.seed))
    print(f"Shared replay collected {collection['positions']} positions", flush=True)

    models = {}
    report = {
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "cards_sha256": sha256(args.cards.read_bytes()).hexdigest(),
        "nobles_sha256": sha256(args.nobles.read_bytes()).hexdigest(),
        "train_seed": args.seed, "eval_seed": args.eval_seed, "simulations": args.simulations,
        "plan_prior_weight": args.plan_prior_weight, "plan_cards": args.plan_cards, "plan_beam": args.plan_beam,
        "optimizer_steps": args.optimizer_steps, "batch_size": args.batch_size, "lr": 2e-4,
        "shared_replay": collection, "arms": {}, "direct_comparison": {},
    }
    with ReplayRing(collection["positions"]) as replay:
        for episode in episodes:
            replay.append(*episode)
        for representation in ("off", "features", "attention"):
            torch.manual_seed(args.seed)
            # Reload even for the baseline: training must leave the common initialization intact.
            model = with_plans(load_checkpoint(args.checkpoint, device)[0],
                               representation, args.plan_cards, args.plan_beam)
            optimizer = torch.optim.AdamW(model.parameters(), lr=report["lr"])
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
            torch.manual_seed(args.seed)
            losses = _update(model, replay, optimizer, schedule, args, device, args.optimizer_steps)
            save_checkpoint(args.output_dir / f"{representation}.pt", model, seed=args.seed,
                            training={"stage": "plan_ablation", "representation": representation})
            models[representation] = model
            report["arms"][representation] = {"losses": losses}

    baseline_search = SearchConfig(args.simulations)

    def factory(model, config):
        def create(seed):
            return HybridAgent(NeuralAgent(model, amp=args.amp), seed=seed, mode="always",
                               endgame=False, search=config)
        return create

    path = args.output_dir / "ablation.json"
    write_json(path, report)
    for arm in ("off", "features", "attention", "guided"):
        guided = arm == "guided"
        model = models["attention" if guided else arm]
        report["arms"].setdefault(arm, {"same_weights_as": "attention"})["arena"] = quick_eval(
            catalog, args.eval_games, args.eval_seed,
            contender=factory(model, guided_search if guided else baseline_search),
            opponent=factory(models["off"], baseline_search), names=(arm, "baseline"),
            parallel_games=args.workers,
        )
        write_json(path, report)
        arena = report["arms"][arm]["arena"]
        print(f"{arm}: {arena[arm + '_wins']}/{args.eval_games} wins vs baseline", flush=True)
    report["direct_comparison"] = quick_eval(
        catalog, args.eval_games, args.eval_seed,
        contender=factory(models["attention"], guided_search),
        opponent=factory(models["attention"], baseline_search), names=("guided", "attention"),
        parallel_games=args.workers,
    )
    write_json(path, report)


if __name__ == "__main__":
    main()
