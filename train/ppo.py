"""Masked PPO self-play with current, historical, and Greedy opponents."""

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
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
from .data import Batch, EpisodeTrace, Example, Frame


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

    advantage = 0.0
    next_value = 0.0
    next_turn = trace.completed[seat]
    reward = trace.outcome(seat)
    trajectory = []
    for frame, log_prob, value in reversed(frames):
        turn = frame.timing.completed[seat]
        delta_turns = next_turn - turn
        # A payment, discard or noble sub-step does not advance the player's clock.
        discount = gamma ** delta_turns
        advantage = reward + discount * next_value - value + discount * gae_lambda ** delta_turns * advantage
        trajectory.append(RolloutStep(trace.example(frame), log_prob, advantage, advantage + value))
        reward, next_value, next_turn = 0.0, value, turn
    return trajectory[::-1], step


def _update(model, optimizer, steps: list[RolloutStep], args, device: torch.device) -> dict:
    data = Batch.stack([step.example for step in steps])
    old_log_probs = torch.tensor([step.old_log_prob for step in steps], dtype=torch.float32)
    advantages = torch.tensor([step.advantage for step in steps], dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    value_targets = torch.tensor([step.value_target for step in steps], dtype=torch.float32)
    totals = dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, horizon_loss=0.0, score_diff_loss=0.0,
                  approx_kl=0.0, clip_fraction=0.0)
    model.train()
    for _ in range(args.epochs):
        for indices in torch.randperm(len(data)).split(args.batch_size):
            batch = data.take(indices, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                prediction = model(batch.tokens, batch.masks)
            distribution = torch.distributions.Categorical(logits=prediction.logits, validate_args=False)
            log_ratio = distribution.log_prob(batch.actions) - old_log_probs[indices].to(device)
            ratio = log_ratio.exp()
            advantage = advantages[indices].to(device)
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = F.mse_loss(prediction.value, value_targets[indices].to(device))
            entropy = distribution.entropy().mean()
            horizon, score = auxiliary_losses(prediction, batch)
            loss = (policy_loss + args.value_weight * value_loss - args.entropy_weight * entropy
                    + args.horizon_weight * horizon + args.score_weight * score)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            approx_kl = ((ratio - 1) - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > args.clip).float().mean()
            values = (loss, policy_loss, value_loss, entropy, horizon, score, approx_kl, clip_fraction)
            for name, value in zip(totals, values):
                totals[name] += value.item() * len(batch)
    return {key: value / (len(data) * args.epochs) for key, value in totals.items()}


def _matchups(catalog: Catalog, model: ActorCritic, historical: ActorCritic, args) -> dict:
    def contender(seed: int) -> NeuralAgent:
        return NeuralAgent(model, temperature=1.0, seed=seed, amp=args.amp)

    def history(seed: int) -> NeuralAgent:
        return NeuralAgent(historical, temperature=1.0, seed=seed, amp=args.amp)

    return {
        "greedy": quick_eval(catalog, args.eval_games, args.seed + 1, contender=contender,
                             opponent=lambda seed: GreedyAgent(), names=("policy", "greedy")),
        "history": quick_eval(catalog, args.eval_games, args.seed + 1, contender=contender,
                              opponent=history, names=("policy", "history")),
    }


def _optimizer_model(args, device: torch.device, parser: argparse.ArgumentParser) -> ActorCritic:
    if args.from_scratch:
        return build_model(model_config(args)).to(device)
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
    return parser, args


def main(argv: list[str] | None = None) -> None:
    parser, args = _parse(argv)
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    model = _optimizer_model(args, device, parser)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    snapshots = deque([(0, deepcopy(model).eval())], maxlen=args.history_size)
    rng = Random(args.seed)
    metadata = argument_metadata(args, source, device)
    history = []
    best = (-1.0, -float("inf"))
    games_played = 0
    for update in range(1, args.updates + 1):
        start = perf_counter()
        mirror = deepcopy(model).eval()
        trajectories = []
        opponents = Counter()
        micro_steps = 0
        for _ in range(args.games_per_update):
            choice = rng.random()
            opponent_seed, learner_seed, board_seed = (rng.getrandbits(64) for _ in range(3))
            if choice < args.greedy_prob:
                opponent: Agent = GreedyAgent()
                kind = "greedy"
            elif choice < args.greedy_prob + args.history_prob:
                step, historical = rng.choice(snapshots)
                opponent = NeuralAgent(historical, temperature=1.0, seed=opponent_seed, amp=args.amp)
                kind = f"history:{step}"
            else:
                opponent = NeuralAgent(mirror, temperature=1.0, seed=opponent_seed, amp=args.amp)
                kind = "mirror"
            learner = NeuralAgent(model, temperature=1.0, seed=learner_seed, amp=args.amp)
            trajectory, steps = rollout(catalog, board_seed, games_played % 2, learner, opponent, args.gamma, args.gae_lambda)
            games_played += 1
            trajectories.extend(trajectory)
            micro_steps += steps
            opponents[kind] += 1

        record = {"update": update, "games": games_played, "samples": len(trajectories), "opponents": dict(opponents),
                  "rollout_steps_per_sec": micro_steps / (perf_counter() - start)}
        record.update(_update(model, optimizer, trajectories, args, device))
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
