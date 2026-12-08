"""Masked PPO self-play with current, historical, and Greedy opponents."""

import argparse
from collections import Counter, deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from math import cos, isfinite, pi
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from agents import Agent, GreedyAgent
from agents.neural import NeuralAgent
from engine import Catalog, WorldState
from engine.catalog_cli import load_catalog
from eval.quick_eval import MAX_STEPS_PER_GAME, quick_eval
from nn.checkpoints import load_checkpoint, save_checkpoint
from nn.models import ActorCritic, build_model

from .common import add_model_args, add_runtime_args, argument_metadata, auxiliary_losses, configure_runtime, model_config, write_json
from .data import Batch, EpisodeResult, EpisodeTrace, Example, Frame
from .parallel import GameSpec, ParallelGames, Request, batch_inputs


@dataclass(frozen=True)
class RolloutStep:
    example: Example
    old_log_prob: float
    advantage: float
    value_target: float


def rollout(
    catalog: Catalog, board_seed: int, seat: int, learner: NeuralAgent, opponent: Agent, gamma: float, gae_lambda: float,
) -> tuple[list[RolloutStep], int]:
    world = WorldState.new(catalog, seed=board_seed)
    trace = EpisodeTrace(world)
    frames = []
    for step in range(1, MAX_STEPS_PER_GAME + 1):
        actor = world.active_player
        obs, mask = world.get_observation(actor), world.legal_mask()
        if actor == seat:
            tokens, mask_tensor = learner.encode(obs, mask)
            action, log_prob, value = learner.sample_for_training(tokens, mask_tensor)
            frames.append((Frame(tokens, mask_tensor, action, seat, trace.timing()), log_prob, value))
        else:
            action = opponent.select_action(obs, mask)
        trace.step(action)
        if world.winners is not None:
            break
    else:
        raise RuntimeError(f"PPO game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={board_seed}, seat={seat}")

    return _trajectory(frames, trace.result(), seat, gamma, gae_lambda), step


def _trajectory(frames, result: EpisodeResult, seat: int, gamma: float, gae_lambda: float) -> list[RolloutStep]:
    advantage = 0.0
    next_value = 0.0
    next_turn = result.completed[seat]
    reward = result.outcome(seat)
    trajectory = []
    for frame, log_prob, value in reversed(frames):
        turn = frame.timing.completed[seat]
        delta_turns = next_turn - turn
        # A payment, discard or noble sub-step does not advance the player's clock.
        discount = gamma ** delta_turns
        advantage = reward + discount * next_value - value + discount * gae_lambda ** delta_turns * advantage
        trajectory.append(RolloutStep(result.example(frame), log_prob, advantage, advantage + value))
        reward, next_value, next_turn = 0.0, value, turn
    return trajectory[::-1]


def _parallel_rollout(pool, specs, models, args) -> tuple[list[RolloutStep], int, dict]:
    policies = {id(model): NeuralAgent(model, amp=args.amp) for model in models.values()}
    generators = {(spec.index, seat): torch.Generator().manual_seed(seed) for spec in specs
                  for seat, seed in ((spec.learner_seat, spec.learner_seed), (1 - spec.learner_seat, spec.opponent_seed))}
    frames = {spec.index: [] for spec in specs}
    metrics = Counter()

    @torch.no_grad()
    def choose(requests: list[Request]) -> list[int]:
        groups = {}
        for index, request in enumerate(requests):
            groups.setdefault(id(models[request.policy]), []).append((index, request))
        actions = [0] * len(requests)
        for weights, entries in groups.items():
            tokens, masks = batch_inputs([request for _, request in entries])
            prediction = policies[weights].predict_batch(tokens, masks)
            logits = prediction.logits.cpu()
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            values = prediction.value.tolist()
            metrics.update(neural_batches=1, neural_rows=len(entries))
            for row, (index, request) in enumerate(entries):
                generator = generators[(request.spec.index, request.seat)]
                action = int(torch.multinomial(probabilities[row], 1, generator=generator).item())
                actions[index] = action
                if request.policy == "learner":
                    frame = Frame(tokens[row], masks[row], action, request.seat, request.timing)
                    frames[request.spec.index].append((frame, log_probs[row, action].item(), values[row]))
        return actions

    completed = pool.play(specs, choose)
    seats = {spec.index: spec.learner_seat for spec in specs}
    trajectories = [step for result in completed for step in _trajectory(
        frames[result.index], result.episode, seats[result.index], args.gamma, args.gae_lambda,
    )]
    metrics["mean_inference_batch_size"] = metrics["neural_rows"] / metrics["neural_batches"]
    return trajectories, sum(result.micro_steps for result in completed), dict(metrics)


def _update(model, optimizer, steps: list[RolloutStep], args, device: torch.device, *, warmup: bool = False) -> dict:
    data = Batch.stack([step.example for step in steps])
    old_log_probs = torch.tensor([step.old_log_prob for step in steps], dtype=torch.float32)
    advantages = torch.tensor([step.advantage for step in steps], dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    value_targets = torch.tensor([step.value_target for step in steps], dtype=torch.float32)
    totals = dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, horizon_loss=0.0, score_diff_loss=0.0,
                  approx_kl=0.0, clip_fraction=0.0)
    model.train()
    heads = {id(parameter) for parameter in model.outcomes.parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(not warmup or id(parameter) in heads)
    seen = updates = 0
    stopped_kl = None
    for _ in range(args.epochs):
        for indices in torch.randperm(len(data)).split(args.batch_size):
            batch = data.take(indices, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                prediction = model(batch.tokens, batch.masks)
            distribution = torch.distributions.Categorical(logits=prediction.logits, validate_args=False)
            log_ratio = distribution.log_prob(batch.actions) - old_log_probs[indices].to(device)
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1) - log_ratio).mean()
            if not warmup and args.target_kl is not None and approx_kl.item() > args.target_kl:
                stopped_kl = approx_kl.item()
                break
            advantage = advantages[indices].to(device)
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = F.mse_loss(prediction.value, value_targets[indices].to(device))
            entropy = distribution.entropy().mean()
            horizon, score = auxiliary_losses(prediction, batch)
            loss = args.value_weight * value_loss + args.horizon_weight * horizon + args.score_weight * score
            if not warmup:
                loss = loss + policy_loss - args.entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            clip_fraction = ((ratio - 1).abs() > args.clip).float().mean()
            values = (loss, policy_loss, value_loss, entropy, horizon, score, approx_kl, clip_fraction)
            for name, value in zip(totals, values):
                totals[name] += value.item() * len(batch)
            seen += len(batch)
            updates += 1
        if stopped_kl is not None:
            break
    return {**{key: value / max(1, seen) for key, value in totals.items()}, "optimizer_steps": updates,
            "critic_warmup": warmup, "early_stop_kl": stopped_kl}


def _matchups(catalog: Catalog, model: ActorCritic, historical: ActorCritic, args) -> dict:
    def contender(seed: int) -> NeuralAgent:
        return NeuralAgent(model, temperature=args.eval_temperature, seed=seed, amp=args.amp)

    def history(seed: int) -> NeuralAgent:
        return NeuralAgent(historical, temperature=args.eval_temperature, seed=seed, amp=args.amp)

    return {
        "greedy": quick_eval(catalog, args.eval_games, args.seed + 1, contender=contender,
                             opponent=lambda seed: GreedyAgent(), names=("policy", "greedy")),
        "history": quick_eval(catalog, args.eval_games, args.seed + 1, contender=contender,
                              opponent=history, names=("policy", "history")),
    }


def _optimizer_model(args, device: torch.device, parser: argparse.ArgumentParser) -> ActorCritic:
    if args.from_scratch:
        return build_model(model_config(args)).to(device)
    if args.preset is not None:
        parser.error("--preset applies when starting from scratch")
    model, _ = load_checkpoint(args.checkpoint, device)
    requested = {"architecture": args.arch, "use_domain_physics": args.domain_physics, "hidden": args.hidden,
                 "d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads}
    if any(value is not None and getattr(model.config, key) != value for key, value in requested.items()):
        parser.error("model overrides must match the checkpoint configuration")
    return model


def _parse(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_model_args(parser)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--checkpoint", type=Path)
    start.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--games-per-update", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--horizon-weight", type=float, default=0.25)
    parser.add_argument("--score-weight", type=float, default=0.075)
    parser.add_argument("--history-prob", type=float, default=0.35)
    parser.add_argument("--greedy-prob", type=float, default=0.15)
    parser.add_argument("--history-size", type=int, default=6)
    parser.add_argument("--snapshot-every", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-games", type=int)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--target-kl", type=float)
    args = parser.parse_args(argv)
    for name, small, regular in (
        ("updates", 2, 50), ("games_per_update", 2, 16), ("epochs", 1, 4), ("eval_games", 2, 20),
        ("snapshot_every", 1, 2), ("eval_every", 1, 5),
    ):
        if getattr(args, name) is None:
            setattr(args, name, small if args.smoke else regular)
    if min(args.updates, args.games_per_update, args.epochs, args.batch_size, args.history_size,
           args.snapshot_every, args.eval_every) < 1 or args.eval_games < 2 or args.eval_games % 2:
        parser.error("use positive training counts and an even number of evaluation games")
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip < 1):
        parser.error("gamma and gae-lambda must be in [0, 1] and clip must be in (0, 1)")
    if not (0 <= args.greedy_prob <= 1 and 0 <= args.history_prob <= 1 - args.greedy_prob):
        parser.error("opponent probabilities must be nonnegative and sum to at most one")
    if not isfinite(args.eval_temperature) or args.eval_temperature < 0:
        parser.error("eval temperature must be finite and nonnegative")
    if args.num_workers < 1 or not 0 <= args.critic_warmup_updates <= args.updates or (args.target_kl is not None and not args.target_kl > 0):
        parser.error("use a positive worker count and KL threshold, and warmup within the update budget")
    return parser, args


def main(argv: list[str] | None = None) -> None:
    parser, args = _parse(argv)
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    model = _optimizer_model(args, device, parser)
    pool = ParallelGames(catalog, min(args.num_workers, args.games_per_update),
                         physics=model.config.physics_enabled, plan=model.config.plan,
                         color_entities=model.config.color_entities)
    with (pool if args.num_workers > 1 else nullcontext()) as parallel:
        _train(model, catalog, source, device, args, parallel)


def _train(model, catalog, source, device, args, pool) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    snapshots = deque([(0, deepcopy(model).eval())], maxlen=args.history_size)
    rng = Random(args.seed)
    metadata = argument_metadata(args, source, device)
    history = []
    best = (-1.0, -float("inf"))
    games_played = 0
    for update in range(1, args.updates + 1):
        start = perf_counter()
        opponents = Counter()
        specs = []
        # No optimizer runs during collection, so identical weight versions can
        # share a forward even when their behavior seeds and roles differ.
        models = {"learner": model, "mirror": model, **{
            f"history:{step}": model if step == update - 1 else snapshot for step, snapshot in snapshots
        }}
        for _ in range(args.games_per_update):
            choice = rng.random()
            opponent_seed, learner_seed, board_seed = (rng.getrandbits(64) for _ in range(3))
            if choice < args.greedy_prob:
                kind = "greedy"
            elif choice < args.greedy_prob + args.history_prob:
                step, _ = rng.choice(snapshots)
                kind = f"history:{step}"
            else:
                kind = "mirror"
            specs.append(GameSpec(games_played, board_seed, games_played % 2, kind, learner_seed, opponent_seed))
            games_played += 1
            opponents[kind] += 1

        telemetry = {"mean_inference_batch_size": 1.0}
        if pool is not None:
            trajectories, micro_steps, telemetry = _parallel_rollout(pool, specs, models, args)
        else:
            trajectories, micro_steps = [], 0
            for spec in specs:
                opponent = (GreedyAgent() if spec.opponent == "greedy" else
                            NeuralAgent(models[spec.opponent], temperature=1.0, seed=spec.opponent_seed, amp=args.amp))
                learner = NeuralAgent(model, temperature=1.0, seed=spec.learner_seed, amp=args.amp)
                trajectory, steps = rollout(catalog, spec.seed, spec.learner_seat, learner, opponent, args.gamma, args.gae_lambda)
                trajectories.extend(trajectory)
                micro_steps += steps

        progress = (update - 1) / max(1, args.updates - 1)
        lr = args.lr if args.lr_schedule == "constant" else args.lr * (0.05 + 0.95 * (1 + cos(pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr
        record = {"update": update, "games": games_played, "samples": len(trajectories), "opponents": dict(opponents),
                  "rollout_steps_per_sec": micro_steps / (perf_counter() - start), "lr": lr, **telemetry}
        record.update(_update(model, optimizer, trajectories, args, device, warmup=update <= args.critic_warmup_updates))
        training = {"stage": "ppo", "update": update, **metadata}
        if update == 1 or update % args.eval_every == 0 or update == args.updates:
            snapshot_update, historical = snapshots[-1]
            matchups = _matchups(catalog, model, historical, args)
            record["evaluation"] = {"history_update": snapshot_update, **matchups}
            greedy = matchups["greedy"]
            scores = greedy["average_scores"]
            quality = (greedy["policy_win_rate"], scores["policy"] - scores["greedy"])
            if quality > best:
                best = quality
                save_checkpoint(args.output_dir / "best.pt", model, seed=args.seed, training=training)
        if update % args.snapshot_every == 0:
            snapshots.append((update, deepcopy(model).eval()))
        history.append(record)
        save_checkpoint(args.output_dir / "last.pt", model, seed=args.seed, training=training)
        write_json(args.output_dir / "ppo.json", {"config": metadata, "updates": history})
        print(f"PPO {update}/{args.updates}: samples={len(trajectories)} loss={record['loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
