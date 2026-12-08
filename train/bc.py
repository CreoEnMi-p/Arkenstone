"""Behavior cloning from noisy Greedy games labeled by clean Greedy."""

import argparse
from random import Random

import torch
from torch.nn import functional as F

from agents import GreedyAgent
from engine import Catalog, WorldState
from engine.catalog_cli import load_catalog
from eval.quick_eval import MAX_STEPS_PER_GAME
from nn.checkpoints import save_checkpoint
from nn.encoding import encode_observation
from nn.models import build_model

from .common import add_model_args, add_runtime_args, argument_metadata, auxiliary_losses, configure_runtime, model_config, write_json
from .data import Batch, EpisodeTrace, Example, Frame


def collect_game(catalog: Catalog, seed: int, rng: Random, epsilon: float, physics: bool, *,
                 color_entities: bool = False) -> list[Example]:
    world = WorldState.new(catalog, seed=seed)
    trace = EpisodeTrace(world)
    greedy = GreedyAgent()
    frames = []
    for _ in range(MAX_STEPS_PER_GAME):
        seat = world.active_player
        obs, mask = world.get_observation(seat), world.legal_mask()
        label = greedy.select_action(obs, mask)
        tokens, mask_tensor = encode_observation(obs, mask, use_domain_physics=physics, color_entities=color_entities)
        frames.append(Frame(tokens, mask_tensor, label, seat, trace.timing()))
        exploratory = rng.choice(tuple(mask.actions())) if rng.random() < epsilon else label
        trace.step(exploratory)
        if world.winners is not None:
            result = trace.result()
            return [result.example(frame) for frame in frames]
    raise RuntimeError(f"BC game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={seed}")


def _epoch(model, data: Batch, args, device: torch.device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    order = torch.randperm(len(data)) if training else torch.arange(len(data))
    totals = dict(loss=0.0, policy_loss=0.0, value_loss=0.0, horizon_loss=0.0, score_diff_loss=0.0, top1=0.0)
    for indices in order.split(args.batch_size):
        batch = data.take(indices, device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                prediction = model(batch.tokens, batch.masks)
            policy = F.cross_entropy(prediction.logits, batch.actions)
            value = F.mse_loss(prediction.value, batch.outcomes)
            horizon, score = auxiliary_losses(prediction, batch)
            loss = policy + args.value_weight * value + args.horizon_weight * horizon + args.score_weight * score
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        top1 = (prediction.logits.argmax(dim=-1) == batch.actions).float().mean()
        for key, metric in zip(totals, (loss, policy, value, horizon, score, top1)):
            totals[key] += metric.item() * len(batch)
    return {key: value / len(data) for key, value in totals.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_model_args(parser)
    parser.add_argument("--games", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--horizon-weight", type=float, default=0.25)
    parser.add_argument("--score-weight", type=float, default=0.075)
    args = parser.parse_args(argv)
    args.games = args.games if args.games is not None else (4 if args.smoke else 100)
    args.epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 8)
    if args.games < 2 or min(args.epochs, args.batch_size) < 1 or not 0 <= args.epsilon <= 1:
        parser.error("at least two games, positive epochs/batch size and epsilon in [0, 1] are required")
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    config = model_config(args)
    model = build_model(config).to(device)
    rng = Random(args.seed)
    training, validation = [], []
    validation_games = max(1, args.games // 5)
    for game in range(args.games):
        store = validation if game < validation_games else training
        store.extend(collect_game(catalog, rng.getrandbits(64), rng, args.epsilon, config.physics_enabled,
                                  color_entities=config.color_entities))
    train_batch, val_batch = Batch.stack(training), Batch.stack(validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    metadata = argument_metadata(args, source, device)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = _epoch(model, train_batch, args, device, optimizer)
        val_metrics = _epoch(model, val_batch, args, device)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            save_checkpoint(args.output_dir / "bc.pt", model, seed=args.seed,
                            training={"stage": "bc", "epoch": epoch, **metadata})
        print(f"BC {epoch}/{args.epochs}: val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.3f}", flush=True)
        write_json(args.output_dir / "bc.json", {"config": metadata, "train_examples": len(train_batch),
                                                "validation_examples": len(val_batch), "epochs": history})


if __name__ == "__main__":
    main()
