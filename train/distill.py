"""Distill a sampled hybrid teacher into an Entity-Attention checkpoint."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent
from engine.catalog_cli import load_catalog
from nn.checkpoints import load_checkpoint, save_checkpoint
from nn.models import Prediction
from search.cli import add_search_tuning_args
from search.gumbel import SearchConfig

from .common import add_runtime_args, argument_metadata, auxiliary_losses, configure_runtime, write_json
from .data import Batch, Frame
from .parallel import GameSpec, ParallelGames, Request, batch_inputs


def _collect(catalog, model, args, search):
    rng = Random(args.seed)
    specs = [GameSpec(index, rng.getrandbits(64), index % 2, "teacher", rng.getrandbits(64), rng.getrandbits(64))
             for index in range(args.games)]
    teachers = {(spec.index, seat): HybridAgent(
        NeuralAgent(model, temperature=1, seed=seed, amp=args.amp),
        seed=seed, mode=args.teacher_mode, endgame=args.endgame, search=search,
    ) for spec in specs for seat, seed in ((spec.learner_seat, spec.learner_seed), (1 - spec.learner_seat, spec.opponent_seed))}
    frames = {spec.index: [] for spec in specs}
    metrics = Counter()

    def choose(requests: list[Request]) -> list[int]:
        tokens, masks = batch_inputs(requests)
        scorer = teachers[(requests[0].spec.index, requests[0].seat)].neural
        # Each teacher samples with a generator on the model's device.
        prediction = scorer.predict_batch(tokens, masks)
        metrics.update(root_batches=1, root_rows=len(requests))
        actions = []
        for row, request in enumerate(requests):
            teacher = teachers[(request.spec.index, request.seat)]
            obs = request.observation
            precomputed = teacher.neural.describe(Prediction(*(x[row:row + 1] for x in prediction)), obs.rules.target_points)
            result = teacher.decide(obs, request.mask, precomputed)
            actions.append(result.action)
            frame = Frame(tokens[row], masks[row], result.action, request.seat, request.timing)
            estimate = result.value if result.searched or (result.endgame or "").startswith("forced") else None
            frames[request.spec.index].append((frame, result.probabilities, estimate))
        return actions

    started = perf_counter()
    with ParallelGames(catalog, min(args.num_workers, args.games), physics=model.config.physics_enabled,
                       include_observations=True, plan=model.config.plan, color_entities=model.config.color_entities) as pool:
        completed = pool.play(specs, choose)
    elapsed = perf_counter() - started
    examples, priors, values = [], [], []
    for game in completed:
        for frame, prior, estimate in frames[game.index]:
            example = game.episode.example(frame)
            target = example.outcome if estimate is None else (1 - args.search_value_weight) * example.outcome + args.search_value_weight * estimate
            examples.append(example)
            priors.append(prior)
            values.append(target)
    for teacher in teachers.values():
        metrics.update(teacher.telemetry)
    return (Batch.stack(examples), torch.tensor(priors, dtype=torch.float32), torch.tensor(values, dtype=torch.float32),
            {**dict(metrics), "games": len(completed), "rollout_steps_per_sec": sum(g.micro_steps for g in completed) / elapsed,
             "mean_root_batch_size": metrics["root_rows"] / metrics["root_batches"]})


def _learn(model, data, priors, targets, args, device, optimizer) -> dict:
    totals = Counter()
    for indices in torch.randperm(len(data)).split(args.batch_size):
        batch = data.take(indices, device)
        target = priors[indices].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
            prediction = model(batch.tokens, batch.masks)
        log_probs = prediction.logits.log_softmax(dim=-1).masked_fill(~batch.masks, 0.0)
        policy_loss = -(target * log_probs).sum(dim=-1).mean()
        value_loss = F.mse_loss(prediction.value, targets[indices].to(device))
        horizon, score = auxiliary_losses(prediction, batch)
        loss = policy_loss + args.value_loss_weight * value_loss + args.horizon_weight * horizon + args.score_weight * score
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        for name, metric in (("loss", loss), ("policy_loss", policy_loss), ("value_loss", value_loss),
                             ("horizon_loss", horizon), ("score_diff_loss", score)):
            totals[name] += metric.item() * len(batch)
    return {name: total / len(data) for name, total in totals.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--simulations", type=int)
    parser.add_argument("--search-depth", type=int)
    add_search_tuning_args(parser)
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--q-norm", choices=("none", "minmax"), default="none")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--teacher-mode", choices=("gated", "always"), default="always")
    parser.add_argument("--endgame", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--search-value-weight", type=float, default=0.5)
    parser.add_argument("--value-loss-weight", type=float, default=0.5)
    parser.add_argument("--horizon-weight", type=float, default=0.25)
    parser.add_argument("--score-weight", type=float, default=0.075)
    args = parser.parse_args(argv)
    for name, small, regular in (("games", 2, 32), ("epochs", 1, 5), ("simulations", 2, 16), ("search_depth", 1, 3)):
        if getattr(args, name) is None:
            setattr(args, name, small if args.smoke else regular)
    if min(args.games, args.epochs, args.simulations, args.search_depth, args.num_workers, args.batch_size) < 1:
        parser.error("training and search counts must be positive")
    if not 0 <= args.search_value_weight <= 1:
        parser.error("search-value-weight must be in [0, 1]")
    try:
        search = SearchConfig(args.simulations, args.search_depth, value_weight=args.value_weight,
                              gumbel_scale=args.gumbel_scale, q_norm=args.q_norm, c_scale=args.c_scale,
                              candidates=args.candidates, auto_candidates=args.auto_candidates,
                              determinization_pool=args.determinization_pool)
    except ValueError as error:
        parser.error(str(error))
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    teacher, _ = load_checkpoint(args.checkpoint, device)
    if teacher.config.architecture == "mlp":
        parser.error("distillation requires an attention checkpoint")
    student = deepcopy(teacher).train()
    data, priors, targets, collection = _collect(catalog, teacher, args, search)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    metadata = argument_metadata(args, source, device)
    history = []
    for epoch in range(1, args.epochs + 1):
        metrics = _learn(student, data, priors, targets, args, device, optimizer)
        history.append({"epoch": epoch, **metrics})
        print(f"Distill {epoch}/{args.epochs}: samples={len(data)} loss={metrics['loss']:.4f}", flush=True)
        save_checkpoint(args.output_dir / "distilled.pt", student, seed=args.seed,
                        training={"stage": "distill", "epoch": epoch, **metadata})
        write_json(args.output_dir / "distill.json", {"config": metadata, "examples": len(data),
                                                    "collection": collection, "epochs": history})


if __name__ == "__main__":
    main()
