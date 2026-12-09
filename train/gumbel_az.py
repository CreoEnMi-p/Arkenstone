"""Continuous Gumbel AlphaZero self-play with randomized playout caps."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import chain
import json
from math import cos, isfinite, pi
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import torch
from torch.nn import functional as F

from agents.neural import NeuralAgent
from engine import ACTION_COUNT
from engine.catalog_cli import load_catalog
from engine.native import NativeBackend, add_backend_arg, load_native
from nn.compact import COMPACT_BYTES, CompactExpansion
from nn.checkpoints import load_checkpoint, save_checkpoint, with_plans
from nn.models import PLAN_MODES, ModelConfig, Prediction, build_model
from nn.native_inference import LeafEvaluator, NativeEvaluator, PipelineEvaluator, measured
from nn.plan_encoding import PLAN_FIRST
from search.cli import add_search_tuning_args
from search.endgame import private_finish_cards, solve_endgame
from search.gumbel import SearchConfig, SearchRequest, gumbel_search_batch
from search.gumbel_native import NativeSearchRequest, native_search_batch

from .common import (add_model_args, add_runtime_args, argument_metadata, auxiliary_losses,
                     configure_runtime, model_config, write_json)
from .continuous import self_play_pool
from .data import Batch, Frame, entity_ids, next_opponent_actions
from .learner import AsyncLearner
from .parallel import GameSpec, NativeGames, ParallelGames, Request, batch_inputs
from .replay import ReplayCredit, ReplayRing
from .signals import (EXPERIMENT, RolloutHeads, Signals, configure_distributions, masked_class_loss,
                      score_distribution, update_ema, value_loss as terminal_value_loss)


class Decision(NamedTuple):
    action: int
    policy: tuple[float, ...]
    search_value: float = float("nan")
    root_value: float | None = None


def _proven_action(request: Request) -> int | None:
    if request.native_position is not None:
        if not request.native_position.proven_win_candidate():
            return None
        tactic = solve_endgame(request.observation, request.mask, proven_only=True)
        return tactic.action if tactic is not None else None
    obs = request.observation
    player = obs.players[obs.viewer]
    cards = [card for card in obs.market if card is not None]
    cards.extend(reserve.card for reserve in player.reserves)
    card_points = max((card.points for card in cards), default=0)
    noble_points = max((noble.points for noble in obs.nobles if noble is not None), default=0)
    if player.score + card_points + noble_points >= obs.rules.target_points or private_finish_cards(obs):
        tactic = solve_endgame(obs, request.mask, proven_only=True)
        return tactic.action if tactic is not None else None
    return None


def _decide(requests, agent, configs, rngs, telemetry, *, encoded=True, endgame=True, backend=None, evaluator=None,
            double_buffer=False, wave_samples=1):
    decisions = {}
    pending = {}
    for index, request in enumerate(requests):
        action = (next(request.mask.actions()) if request.mask.bits.bit_count() == 1 else
                  _proven_action(request) if endgame else None)
        if action is None:
            pending[index] = request
        else:
            decisions[index] = Decision(action, tuple(float(action == a) for a in range(ACTION_COUNT)))
    if pending:
        group = list(pending.values())
        if backend is not None:
            positions = [request.native_position for request in group]
            inputs = (batch_inputs(group) if encoded else
                      backend.encode(positions, [r.mask for r in group], agent.model.config.physics_enabled,
                                     color_entities=agent.model.config.color_entities))
            prediction = measured(backend.profile, "root_inference_wall", evaluator.predict_root, *inputs)
            telemetry["root_inference_rows"] += evaluator.batch_width(len(group))
        elif encoded:
            prediction = agent.predict_batch(*batch_inputs(group))
        else:
            prediction = agent.predict_observations([(r.observation, r.mask) for r in group])
        prediction = Prediction(*(value.float().cpu() for value in prediction))
        normalize = getattr(backend.module, "self_play_root_priors", None) if backend is not None else None
        priors = (normalize(prediction.logits.contiguous().numpy(), [request.mask.bits for request in group])
                  if normalize is not None else None)
        telemetry.update(root_batches=1, root_rows=len(group))
        searches = []
        for row, (index, request) in enumerate(pending.items()):
            prediction_row = Prediction(*(value[row:row + 1] for value in prediction))
            profile = backend.profile if backend is not None else None
            policy = measured(profile, "root_describe_wall", agent.describe, prediction_row, request.target_points)
            if priors is not None:
                policy = replace(policy, probabilities=tuple(priors[row]))
            search = (SearchRequest(request.observation, request.mask, policy, rngs[index], configs[index])
                      if backend is None else NativeSearchRequest(request.mask, policy, rngs[index], configs[index]))
            searches.append(search)
        results = (gumbel_search_batch(searches, agent, telemetry) if backend is None else
                   native_search_batch(backend, positions, searches, agent, telemetry, evaluator=evaluator,
                                       double_buffer=double_buffer, wave_samples=wave_samples))
        for index, search, result in zip(pending, searches, results, strict=True):
            decisions[index] = Decision(result.action, result.probabilities, result.value, search.policy.value)
            telemetry["simulations"] += search.config.simulations
            telemetry["depth_sum"] += result.mean_depth * search.config.simulations
            telemetry["max_depth"] = max(telemetry["max_depth"], result.max_depth)
    return [decisions[index] for index in range(len(requests))]


def _game_specs(args, rng):
    return [GameSpec(index, rng.getrandbits(64), index % 2, "self", rng.getrandbits(64), rng.getrandbits(64))
            for index in range(args.games_per_wave)]


def _collect(pool, model, args, search, rng, *, evaluator=None, signals=Signals()):
    agent = NeuralAgent(model, amp=args.amp)
    if evaluator is None and pool.backend is not None:
        profile = Counter() if args.profile else None
        evaluator = NativeEvaluator(agent, profile=profile)
    profile = evaluator.profile if evaluator is not None else None
    if profile is not None:
        profile.clear()
    specs = _game_specs(args, rng)
    frames = {spec.index: [] for spec in specs}
    generators = {(spec.index, seat): Random(spec.learner_seed if seat == spec.learner_seat else spec.opponent_seed)
                  for spec in specs for seat in range(2)}
    quick = replace(search, simulations=args.fast_simulations)
    telemetry = Counter()

    def choose(requests: list[Request]) -> list[int]:
        rngs = [generators[(r.spec.index, r.seat)] for r in requests]
        deep = [local.random() < args.deep_fraction for local in rngs]
        decisions = _decide(requests, agent, [search if flag else quick for flag in deep], rngs, telemetry,
                            endgame=args.endgame, backend=pool.backend, evaluator=evaluator,
                            double_buffer=args.double_buffer, wave_samples=getattr(args, "wave_samples", 1))
        actions = []
        for request, decision, flag in zip(requests, decisions, deep, strict=True):
            frame = Frame(torch.from_numpy(request.tokens), torch.from_numpy(request.legal), decision.action,
                          request.seat, request.timing,
                          entity_ids(request.observation) if signals.ownership_weight else None)
            policy = decision.policy if flag or signals.fast_policy_weight else (0.0,) * ACTION_COUNT
            frames[request.spec.index].append((frame, policy, flag, decision.search_value))
            actions.append(decision.action)
        return actions

    start = perf_counter()
    if pool.backend is not None:
        pool.backend.profile = profile
    try:
        games = pool.play(specs, choose)
    finally:
        if pool.backend is not None:
            pool.backend.profile = None
    elapsed = perf_counter() - start
    episodes = []
    for game in games:
        positions, policies, deep, search_values = zip(*frames[game.index], strict=True)
        batch = Batch.stack([game.episode.example(frame) for frame in positions])
        batch = replace(batch,
                        opp_actions=next_opponent_actions(positions) if signals.opp_policy_weight else None,
                        search_values=torch.tensor(search_values, dtype=torch.float32)
                        if signals.search_value_weight else None)
        episodes.append((batch, torch.tensor(policies, dtype=torch.float32), torch.tensor(deep)))

    positions = sum(game.micro_steps for game in games)
    return episodes, {
        "games": len(games), "positions": positions, "seconds": elapsed,
        "mean_rounds": sum(min(game.episode.completed) for game in games) / len(games),
        "games_per_second": len(games) / elapsed, "games_per_minute": len(games) * 60 / elapsed,
        "positions_per_second": positions / elapsed,
        "simulations_per_second": telemetry["simulations"] / elapsed,
        "simulations": telemetry["simulations"],
        "deep_fraction": sum(mask.sum().item() for _, _, mask in episodes) / positions,
        "mean_root_batch": telemetry["root_rows"] / max(1, telemetry["root_batches"]),
        "mean_leaf_batch": telemetry["leaf_rows"] / max(1, telemetry["leaf_batches"]),
        "max_leaf_batch": telemetry["max_leaf_batch"], "max_depth": telemetry["max_depth"],
        "mean_inference_batch": (telemetry["inference_rows"] or telemetry["leaf_rows"]) /
                                max(1, telemetry["leaf_batches"]),
        "max_inference_batch": telemetry["max_inference_batch"] or telemetry["max_leaf_batch"],
        "mean_depth": telemetry["depth_sum"] / max(1, telemetry["simulations"]),
        "padding_fraction": (max(0, telemetry["inference_rows"] - telemetry["leaf_rows"])
                             + max(0, telemetry["root_inference_rows"] - telemetry["root_rows"])) /
                            max(1, telemetry["inference_rows"] + telemetry["root_inference_rows"]),
        **({"profile_ns": {name: value for name, value in profile.items() if name != "unpack_count"},
            "actor_observations_unpacked": profile["unpack_count"]} if profile is not None else {}),
    }


def _losses(prediction, batch, policy, policy_mask, signals=Signals()):
    log_probs = prediction.logits.float().log_softmax(dim=-1).masked_fill(~batch.masks, 0.0)
    policy_rows = -(policy * log_probs).sum(dim=-1)
    weights = torch.where(policy_mask, 1.0, signals.fast_policy_weight) if signals.fast_policy_weight else policy_mask
    policy_loss = (policy_rows * weights).sum() / weights.sum().clamp_min(1)
    value_loss = terminal_value_loss(prediction.value, batch.outcomes, batch.search_values,
                                     wdl=signals.wdl, weight=signals.search_value_weight)
    score_targets = score_distribution(batch.score_diffs) if signals.hl_gauss else None
    horizon, score = auxiliary_losses(prediction, batch, score_targets=score_targets)
    return policy_loss, value_loss, horizon, score


@torch.inference_mode()
def _fresh_value_loss(model, replay, positions, device, *, amp, expansion=None):
    if not model.config.wdl:
        return None
    batch = replay.recent_value_batch(positions, 128, device)
    if batch is None:
        return None
    tokens, masks, outcomes = batch
    if expansion is not None:
        tokens = expansion(tokens)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        prediction, *_ = model.training_outputs(tokens, masks)
    return terminal_value_loss(prediction.value, outcomes, None, wdl=True, weight=0).item()


def _update(model, replay, optimizer, scheduler, args, device, steps, *, signals=None, heads=None, ema=None, profile=None):
    if signals is None:
        signals = Signals(wdl=model.config.wdl, hl_gauss=model.config.hl_gauss)
    model.train()
    totals = defaultdict(list)
    timings = []
    asynchronous = getattr(args, "pipeline", False) and not args.sync_train
    for _ in range(steps):
        events = (tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
                  if profile is not None and device.type == "cuda" else ())
        batch, policy, mask = replay.sample(args.batch_size, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
            prediction, plan_values, context, entities = model.training_outputs(batch.tokens, batch.masks)
            ownership, opponent = heads(context, entities) if heads is not None else (None, None)
        policy_loss, value_loss, horizon, score = _losses(prediction, batch, policy, mask, signals)
        loss = policy_loss + value_loss + 0.25 * horizon + 0.075 * score
        if ownership is not None:
            ownership_loss = masked_class_loss(ownership, batch.ownership)
            loss = loss + signals.ownership_weight * ownership_loss
            totals["ownership_loss"].append(ownership_loss.detach())
        if opponent is not None:
            opponent_loss = masked_class_loss(opponent, batch.opp_actions)
            loss = loss + signals.opp_policy_weight * opponent_loss
            totals["opp_policy_loss"].append(opponent_loss.detach())
        if plan_values is not None:
            # Outcome of the played continuation, conditioned on agreeing with
            # the route's first action. Unplayed routes have no outcome label.
            first = batch.tokens[:, model.config.entity_rows:, PLAN_FIRST].long()
            played = first == batch.actions[:, None] + 1
            errors = (plan_values - batch.outcomes[:, None]).square()
            plan_loss = (errors * played).sum() / played.sum().clamp_min(1)
            loss = loss + 0.1 * plan_loss
            totals["plan_loss"].append(plan_loss.detach())
        optimizer.zero_grad(set_to_none=True)
        if events:
            events[0].record()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(chain(model.parameters(), heads.parameters()) if heads is not None
                                      else model.parameters(), 1.0)
        optimizer.step()
        if events:
            events[1].record()
        scheduler.step()
        if ema is not None:
            update_ema(ema, model, signals.ema_decay)
        for name, value in (("loss", loss), ("policy_loss", policy_loss), ("value_loss", value_loss),
                            ("horizon_loss", horizon), ("score_diff_loss", score)):
            totals[name].append(value.detach())
        if events:
            timings.append(events)
        if not asynchronous:
            for values in totals.values():
                values[-1] = values[-1].item()
    losses = {name: (torch.stack(values).sum().item() if asynchronous else sum(values)) / steps
              for name, values in totals.items()}
    if timings:
        profile["adamw_backward"] += sum(round(start.elapsed_time(end) * 1_000_000)
                                         for start, end in timings)
    return losses


def _evaluate(pool, model, reference, args, search, seed):
    agent, snapshot = NeuralAgent(model, amp=args.amp), NeuralAgent(reference, amp=args.amp)
    evaluators = {scorer: NativeEvaluator(scorer) for scorer in (agent, snapshot)} if pool.backend is not None else {}
    config = replace(search, simulations=args.eval_simulations, gumbel_scale=0)
    rng = Random(seed)
    boards = [(rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
              for _ in range(args.eval_games // 2)]
    report = {}
    for opponent in ("greedy", "reference"):
        specs = [GameSpec(2 * index + seat, board, seat, opponent, learner, rival)
                 for index, (board, learner, rival) in enumerate(boards) for seat in range(2)]
        generators = {(spec.index, role): Random(policy_seed) for spec in specs
                      for role, policy_seed in (("learner", spec.learner_seed), ("reference", spec.opponent_seed))}
        telemetry = Counter()

        def choose(requests):
            actions = {}
            for role, scorer in (("learner", agent), ("reference", snapshot)):
                group = [request for request in requests if request.policy == role]
                config_a, config_b = scorer.model.config, model.config
                encoded = (config_a.physics_enabled, config_a.plan, config_a.color_entities) == (
                    config_b.physics_enabled, config_b.plan, config_b.color_entities)
                search_config = config if role == 'learner' else replace(config, plan_prior_weight=0)
                decisions = _decide(group, scorer, [search_config] * len(group),
                                    [generators[(r.spec.index, role)] for r in group], telemetry, encoded=encoded,
                                    endgame=args.endgame, backend=pool.backend, evaluator=evaluators.get(scorer),
                                    double_buffer=args.double_buffer)
                actions.update((r.spec.index, decision[0]) for r, decision in zip(group, decisions, strict=True))
            return [actions[request.spec.index] for request in requests]

        start = perf_counter()
        games = pool.play(specs, choose)
        outcomes = [game.episode.outcome(spec.learner_seat) for game, spec in zip(games, specs, strict=True)]
        margins = [game.episode.scores[spec.learner_seat] - game.episode.scores[1 - spec.learner_seat]
                   for game, spec in zip(games, specs, strict=True)]
        report[opponent] = {
            "wins": outcomes.count(1), "losses": outcomes.count(-1), "draws": outcomes.count(0),
            "win_rate": outcomes.count(1) / len(outcomes), "mean_outcome": sum(outcomes) / len(outcomes),
            "mean_score_diff": sum(margins) / len(margins), "seconds": perf_counter() - start,
            "mean_depth": telemetry["depth_sum"] / max(1, telemetry["simulations"]),
            "max_depth": telemetry["max_depth"],
            "game_results": [{"board_seed": spec.seed, "learner_seat": spec.learner_seat,
                              "learner_seed": spec.learner_seed, "opponent_seed": spec.opponent_seed,
                              "scores": list(game.episode.scores), "outcome": outcome,
                              "score_diff": margin, "micro_steps": game.micro_steps}
                             for spec, game, outcome, margin in zip(specs, games, outcomes, margins, strict=True)],
        }
    return {"seed": seed, "opponents": report}


def _schedule(args, optimizer):
    def multiplier(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = min(1.0, (step - args.warmup_steps) / (args.decay_steps - args.warmup_steps))
        return 0.1 + 0.9 * (1 + cos(pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _cpu_weights(model):
    return {name: value.detach().to(device="cpu", copy=True) for name, value in model.state_dict().items()}


def _selection_score(evaluation, reference_weight=0.5):
    opponents = evaluation["opponents"]
    greedy, reference = opponents["greedy"], opponents["reference"]
    # Equal weights retain the scale persisted by older resumable checkpoints.
    return tuple(2 * (1 - reference_weight) * greedy[metric] + 2 * reference_weight * reference[metric]
                 for metric in ("mean_outcome", "mean_score_diff"))


def _numbered_waves(directory):
    for path in directory.glob("wave-*.pt"):
        match = re.fullmatch(r"wave-([0-9]{4,})\.pt", path.name)
        if match and path.is_file():
            wave = int(match[1])
            if path.name == f"wave-{wave:04d}.pt":
                yield wave, path


def _prune_waves(directory, keep_last):
    for _, path in sorted(_numbered_waves(directory), reverse=True)[keep_last:]:
        path.unlink()


def _validate_output(parser, args, previous_wave):
    directory = args.output_dir
    last = directory / "last.pt"
    log = directory / "gumbel_az.json"
    numbered = list(_numbered_waves(directory))
    if not numbered and not any(path.exists() for path in
                                (last, log, directory / "best.pt", directory / "final_eval.json")):
        return
    if args.resume is None or args.resume.resolve() != last.resolve():
        parser.error(f"{directory} already contains Gumbel-AZ outputs. "
                     "Choose a new --output-dir or resume its last.pt.")
    if any(wave > previous_wave for wave, _ in numbered):
        parser.error(f"{directory} contains numbered snapshots newer than resume wave {previous_wave}. "
                     "Choose a new --output-dir.")
    if log.is_file():
        try:
            history = json.loads(log.read_text(encoding="utf-8"))["waves"]
            newer_log = bool(history) and history[-1]["wave"] > previous_wave
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Cannot verify the training log in {directory}: {error}. Choose a new --output-dir.")
        if newer_log:
            parser.error(f"{directory} records training beyond resume wave {previous_wave}. "
                         "Choose a new --output-dir.")


def _restore_best(path, model, seed, entry, weights):
    training = {"stage": "gumbel_az", "wave": entry["wave"], "selection": entry["selection"]}
    saved = torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else {}
    if saved.get("seed") != seed or saved.get("training") != training:
        model.load_state_dict(weights)
        save_checkpoint(path, model, seed=seed, training=training)


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_model_args(parser)
    add_backend_arg(parser)
    parser.add_argument("--plan-mode", choices=PLAN_MODES, help="Extend an entity checkpoint with multicard plans")
    parser.add_argument("--plan-cards", type=int, choices=range(3, 6))
    parser.add_argument("--plan-beam", type=int)
    parser.add_argument("--plan-prior-weight", type=float, default=0.0,
                        help="Deprecated static search-prior experiment")
    parser.add_argument("--double-buffer", action=argparse.BooleanOptionalAction, default=False,
                        help="Overlap alternate native search waves with CUDA inference")
    parser.add_argument("--pool-slots", type=int,
                        help="Total continuous Rust self-play slots (0 uses the original collector)")
    parser.add_argument("--pipeline", action="store_true",
                        help="Use CUDA A/B self-play and compact replay with an asynchronous learner")
    parser.add_argument("--sync-train", action="store_true",
                        help="Keep learner updates at the wave boundary")
    parser.add_argument("--profile-trace", type=Path,
                        help="Save a short torch.profiler CPU/CUDA trace from the first continuous wave")
    parser.add_argument("--wave-samples", type=int, default=1, help="Simulations per surviving root action per wave")
    parser.add_argument("--inference-batch", type=int, help="Inference batch capacity per lane")
    parser.add_argument("--compile", action="store_true", help="Compile fixed-width CUDA leaf inference")
    parser.add_argument("--unpadding", action="store_true", help="Run Color-Attention on present entities only")
    parser.add_argument("--profile", action="store_true", help="Record native CPU and CUDA stage timings")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--checkpoint", type=Path, help="Initialize from existing BC, PPO or AZ weights")
    initialization.add_argument("--resume", type=Path, help="Continue a previous Gumbel-AZ last.pt")
    parser.add_argument("--eval-opponent", type=Path, help="Frozen historical checkpoint (default: initial weights)")
    parser.add_argument("--reference-weight", type=float, default=0.5,
                        help="Fraction of selection weight assigned to the reference instead of Greedy")
    parser.add_argument("--keep-last", type=int, default=3, help="Number of numbered wave checkpoints to keep")
    parser.add_argument("--replay-mmap", type=Path, help="Directory for a temporary memory-mapped replay")
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--replay-ratio", type=float, default=2.0, help="Sampled replay positions per new position")
    parser.add_argument("--training-signals", action="store_true",
                        help="Enable experimental WDL, HL-Gauss, ownership, dynamic replay and EMA")
    parser.add_argument("--wdl", action=argparse.BooleanOptionalAction)
    parser.add_argument("--hl-gauss", action=argparse.BooleanOptionalAction)
    parser.add_argument("--ownership-weight", type=float, help="Ownership CE weight (0.25 with --training-signals)")
    parser.add_argument("--opp-policy-weight", type=float, help="Opponent's first action CE weight (default 0)")
    parser.add_argument("--search-value-weight", type=float, help="Experimental search value mix (default 0)")
    parser.add_argument("--fast-policy-weight", type=float, help="Shallow search policy row weight (default 0)")
    parser.add_argument("--replay-window-scale", type=float, help="Coefficient of N**0.75 (0 disables the window)")
    parser.add_argument("--ema-decay", type=float, help="EMA on each optimizer step (0 disables EMA)")
    parser.add_argument("--warmup-games", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--games-per-wave", type=int)
    parser.add_argument("--waves", type=int, help="Target total waves, including any resumed waves")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=50_000)
    parser.add_argument("--deep-fraction", type=float, default=0.25)
    parser.add_argument("--fast-simulations", type=int)
    parser.add_argument("--deep-simulations", type=int)
    add_search_tuning_args(parser)
    parser.add_argument("--search-depth", type=int, help="Legacy depth cap in micro-steps")
    parser.add_argument("--turn-depth", type=int, help="Depth cap in completed player turns")
    parser.add_argument("--c-visit", type=float, default=50.0)
    parser.add_argument("--q-norm", choices=("none", "minmax"), default="none")
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument("--endgame", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-games", type=int)
    parser.add_argument("--eval-simulations", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-seed", type=int, default=684217)
    parser.add_argument("--final-eval-seed", type=int, default=958193)
    parser.add_argument("--final-eval", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    args.profile = args.profile or bool(args.profile_trace)
    if args.pool_slots is None:
        args.pool_slots = (8 if args.smoke else 2048) if args.pipeline else 0
    if args.inference_batch is None:
        args.inference_batch = min(2048, max(1, (args.pool_slots + 1) // 2)) if args.pipeline else 256
    if args.batch_size is None:
        args.batch_size = (32 if args.smoke else 512) if args.pipeline else 128
    if args.games_per_wave is None and args.pipeline and not args.smoke:
        args.games_per_wave = args.pool_slots
    for name, smoke, regular in (("waves", 2, 100), ("games_per_wave", 4, 16),
                                 ("warmup_games", 2, 32), ("fast_simulations", 4, 16),
                                 ("deep_simulations", 16, 128), ("eval_games", 2, 16),
                                 ("eval_simulations", 4, 32), ("eval_every", 1, 5)):
        if getattr(args, name) is None:
            setattr(args, name, smoke if args.smoke else regular)
    if min(args.waves, args.games_per_wave, args.fast_simulations, args.deep_simulations,
           args.batch_size, args.eval_simulations, args.replay_capacity, args.eval_every) < 1:
        parser.error("training, evaluation and search counts must be positive")
    if args.keep_last < 0 or not 0 <= args.reference_weight <= 1:
        parser.error("keep-last must be nonnegative and reference-weight must be in [0, 1]")
    if args.num_workers is not None and args.num_workers < 1:
        parser.error("--num-workers must be positive")
    if args.warmup_games < 0 or not 0 <= args.warmup_steps < args.decay_steps:
        parser.error("invalid warmup or cosine schedule")
    if args.rust_threads is not None and args.rust_threads < 1:
        parser.error("--rust-threads must be positive")
    if not all(isfinite(number) and number > 0 for number in (args.lr, args.replay_ratio)):
        parser.error("learning rate and replay ratio must be finite and positive")
    if not 0 <= args.deep_fraction <= 1 or args.deep_simulations < args.fast_simulations:
        parser.error("invalid playout cap mix")
    if args.eval_games < 2 or args.eval_games % 2 or len({args.seed, args.eval_seed, args.final_eval_seed}) != 3:
        parser.error("evaluation requires an even game count and distinct training, selection and final seeds")
    if args.plan_beam is not None and args.plan_beam < 1:
        parser.error("--plan-beam must be positive")
    if args.resume and any(value is not None for value in (args.plan_mode, args.plan_beam, args.plan_cards)):
        parser.error("plan encoding is restored from --resume; omit the plan model options")
    if args.preset is not None and (args.resume or args.checkpoint):
        parser.error("--preset applies when starting from scratch")
    if args.resume and args.eval_opponent:
        parser.error("the resume checkpoint already contains the frozen evaluation opponent")
    try:
        search = SearchConfig(args.deep_simulations, args.search_depth, candidates=args.candidates,
                              gumbel_scale=args.gumbel_scale, q_norm=args.q_norm, turn_depth=args.turn_depth,
                              c_visit=args.c_visit, c_scale=args.c_scale, plan_prior_weight=args.plan_prior_weight,
                              auto_candidates=args.auto_candidates, determinization_pool=args.determinization_pool)
    except ValueError as error:
        parser.error(str(error))
    return parser, args, search


def _signal_options(args, model, state):
    if args.training_signals:
        defaults = EXPERIMENT
    elif state is not None:
        defaults = Signals(**state["contract"].get("signals", {}))
    else:
        defaults = Signals(wdl=model.config.wdl, hl_gauss=model.config.hl_gauss)
    return replace(defaults, **{name: value for name in asdict(defaults)
                                if (value := getattr(args, name)) is not None})


def _training_contract(args, catalog, signals=Signals()):
    names = ("seed", "replay_ratio", "batch_size", "warmup_steps", "decay_steps", "lr",
             "eval_seed", "eval_games", "eval_simulations", "endgame", "candidates", "search_depth",
             "turn_depth", "c_visit", "c_scale", "q_norm")
    contract = {"catalog": sha256(repr(catalog).encode()).hexdigest(),
                **{name: getattr(args, name) for name in names}}
    for name in ("plan_prior_weight", "auto_candidates", "determinization_pool"):
        if value := getattr(args, name):
            contract[name] = value
    if args.reference_weight != 0.5:
        contract["reference_weight"] = args.reference_weight
    if signals != Signals():
        contract["signals"] = asdict(signals)
    for name, default in (("pool_slots", 0), ("wave_samples", 1), ("compile", False), ("unpadding", False),
                          ("inference_batch", 256)):
        value = getattr(args, name, default)
        if value != default:
            contract[name] = value
    if getattr(args, "pipeline", False):
        contract.update(pipeline=True, sync_train=args.sync_train)
    return contract


def main(argv: list[str] | None = None) -> None:
    parser, args, search = _parse(argv)
    device = configure_runtime(args, parser)
    catalog, source = load_catalog(args, parser)
    model, metadata = (load_checkpoint(args.resume or args.checkpoint, device, load_training_state=bool(args.resume))
                       if args.resume or args.checkpoint else (build_model(model_config(args)).to(device), {}))
    state = metadata.get("training_state")
    if args.resume and (state is None or state.get("version") != 1):
        parser.error("--resume requires a resumable Gumbel-AZ checkpoint")
    signals = _signal_options(args, model, state)
    if not all(isfinite(value) and value >= 0 for value in
               (signals.ownership_weight, signals.opp_policy_weight, signals.replay_window_scale)):
        parser.error("auxiliary weights and replay window scale must be finite and nonnegative")
    if not 0 <= signals.search_value_weight <= 1 or not 0 <= signals.fast_policy_weight <= 1:
        parser.error("search value and fast policy weights must be in [0, 1]")
    if not 0 <= signals.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    contract = _training_contract(args, catalog, signals)
    if args.resume and state["contract"] != contract:
        parser.error("catalog, optimizer schedule, selection or training signals differ from the resume checkpoint")
    _validate_output(parser, args, state["wave"] if args.resume else 0)
    if any(value is not None for value in (args.plan_mode, args.plan_cards, args.plan_beam)):
        try:
            model = with_plans(model, args.plan_mode or model.config.plan_mode,
                               args.plan_cards or model.config.plan_cards, args.plan_beam or model.config.plan_beam)
        except ValueError as error:
            parser.error(str(error))
    if not args.resume:
        reference = load_checkpoint(args.eval_opponent, device)[0] if args.eval_opponent else deepcopy(model)
        model = configure_distributions(model, signals)
    heads = None
    if signals.ownership_weight or signals.opp_policy_weight:
        try:
            with torch.random.fork_rng(devices=[]):
                heads = RolloutHeads(model.config, signals).to(device)
        except ValueError as error:
            parser.error(str(error))
    ema = deepcopy(model).requires_grad_(False).eval() if signals.ema_decay else None
    selection_model = ema if ema is not None else model
    parameters = chain(model.parameters(), heads.parameters()) if heads is not None else model.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    scheduler = _schedule(args, optimizer)
    rng = Random(args.seed)
    completed = previous_wave = 0
    progress = []
    best_score = best_weights = None
    balance = Fraction(0)
    replay_seen = 0

    if args.resume:
        completed, previous_wave, progress = state["games"], state["wave"], state["progress"]
        if previous_wave > args.waves:
            parser.error("--waves cannot precede the saved wave")
        best_score, best_weights = state["best_score"], state["best_weights"]
        balance = Fraction(*state["credit"])
        replay_seen = state.get("replay_seen", sum(row["positions"] for row in progress))
        reference = build_model(ModelConfig(**state["reference_config"])).to(device)
        reference.load_state_dict(state["reference_weights"])
        if heads is not None:
            heads.load_state_dict(state["rollout_heads"])
        if ema is not None:
            ema.load_state_dict(state["ema_weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    plan_search = model.config.plan is not None or reference.config.plan is not None or search.plan_prior_weight
    if plan_search and args.backend == "rust":
        parser.error("multicard planning in Gumbel-AZ uses --backend python")
    try:
        native = load_native("python" if plan_search else args.backend,
                             color_entities=model.config.color_entities or reference.config.color_entities)
    except RuntimeError as error:
        parser.error(str(error))
    if args.pool_slots < 0 or min(args.wave_samples, args.inference_batch) < 1:
        parser.error("pool slots must be nonnegative and wave samples and inference batch must be positive")
    if native is None and (args.pool_slots or args.wave_samples != 1 or args.compile or args.unpadding):
        parser.error("the pool, wave scheduling and buffered inference require the Rust backend")
    if (args.pool_slots or args.wave_samples != 1 or args.compile or args.unpadding) and not hasattr(native, "SelfPlayPool"):
        parser.error("rebuild the Rust extension for continuous or buffered inference")
    if args.pipeline and (device.type != "cuda" or args.pool_slots < 2 or args.unpadding):
        parser.error("--pipeline requires CUDA, at least two pool slots and dense model inference")
    if args.pipeline and getattr(native, "COMPACT_OBSERVATION_BYTES", None) != COMPACT_BYTES:
        parser.error("rebuild the Rust extension for the compact observation ABI")
    if args.profile_trace and (not args.pool_slots or device.type != "cuda"):
        parser.error("--profile-trace requires a CUDA self-play pool")
    if args.double_buffer and (args.pool_slots or args.compile or args.unpadding):
        parser.error("--double-buffer applies to the original synchronous evaluator")
    native_cuda = native is not None and device.type == "cuda"
    if args.num_workers is None:
        args.num_workers = 4 if args.smoke else (16 if native_cuda else 8)
    if args.rust_threads is None and native_cuda:
        args.rust_threads = 16 if args.pipeline else 8
    reference_weights = _cpu_weights(reference)

    metadata = argument_metadata(args, source, device)
    metadata["training_signals"] = asdict(signals)
    metadata["backend"] = "rust" if native is not None else "python"
    backend = NativeBackend(native, catalog, args.rust_threads) if native is not None else None
    if backend is not None:
        metadata["rust_threads"] = native.rust_threads()
    if args.replay_mmap is not None:
        args.replay_mmap.mkdir(parents=True, exist_ok=True)
    replay_dir = TemporaryDirectory(dir=args.replay_mmap) if args.replay_mmap is not None else None
    mmap_path = Path(replay_dir.name) / "positions.npy" if replay_dir is not None else None
    credit = ReplayCredit(args.replay_ratio, args.batch_size, balance)
    fresh_games = 0
    workers = min(args.num_workers, max(args.games_per_wave, args.eval_games))
    pool = (NativeGames(backend, workers, physics=model.config.physics_enabled,
                        color_entities=model.config.color_entities, record_owners=bool(signals.ownership_weight))
            if native is not None else ParallelGames(catalog, workers, physics=model.config.physics_enabled,
                                                       include_observations=True, plan=model.config.plan,
                                                       color_entities=model.config.color_entities,
                                                       record_owners=bool(signals.ownership_weight)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    leaf_runtime = collection_evaluator = expansion = None
    if args.pipeline:
        expansion = CompactExpansion(catalog, physics=model.config.physics_enabled,
                                     color=model.config.color_entities, device=device)
        actor = deepcopy(model).requires_grad_(False).eval()
        leaf_runtime = PipelineEvaluator(NeuralAgent(actor, amp=args.amp), args.inference_batch,
                                         expansion=expansion, compile_model=args.compile, profile=args.profile)
        if args.compile:
            expansion = torch.compile(expansion, dynamic=False, fullgraph=True)
            expansion(torch.zeros((args.batch_size, COMPACT_BYTES), device=device, dtype=torch.uint8))
    elif args.pool_slots or args.compile or args.unpadding:
        try:
            agent = NeuralAgent(model, amp=args.amp)
            leaf_runtime = LeafEvaluator(agent, args.inference_batch, compile_model=args.compile, unpadding=args.unpadding)
            if not args.pool_slots:
                collection_evaluator = NativeEvaluator(agent, profile=Counter() if args.profile else None,
                                                       leaf_runtime=leaf_runtime)
        except ValueError as error:
            parser.error(str(error))
    started = perf_counter()
    learner_context = AsyncLearner(device) if args.pipeline and not args.sync_train else nullcontext()
    try:
        with (ReplayRing(args.replay_capacity, mmap_path, window_scale=signals.replay_window_scale,
                         seen=replay_seen, expansion=expansion) as replay, pool, learner_context as learner):
            for wave in range(previous_wave + 1, args.waves + 1):
                steps = 0
                learner_profile = Counter() if args.profile else None

                def update(count):
                    with torch.profiler.record_function("learner_update") if args.profile else nullcontext():
                        return _update(model, replay, optimizer, scheduler, args, device, count,
                                       signals=signals, heads=heads, ema=ema, profile=learner_profile)

                if learner is not None:
                    learner.start_wave(update)

                def credit_game(positions):
                    nonlocal fresh_games, steps
                    fresh_games += 1
                    if fresh_games >= args.warmup_games:
                        earned = credit.earn(positions)
                        steps += earned
                        if learner is not None:
                            learner.earn(earned)

                wave_started = perf_counter()
                previous_seen = replay.seen
                if args.pool_slots:
                    if args.pipeline:
                        leaf_runtime.sync_weights(model)
                    else:
                        model.eval()
                    trace = nullcontext()
                    if args.profile_trace and wave == previous_wave + 1:
                        args.profile_trace.parent.mkdir(parents=True, exist_ok=True)
                        trace = torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                            schedule=torch.profiler.schedule(wait=16, warmup=4, active=8, repeat=1),
                            on_trace_ready=lambda p: p.export_chrome_trace(str(args.profile_trace)),
                        )
                    with trace as profiler:
                        collection = self_play_pool(
                            backend, leaf_runtime, _game_specs(args, rng), args, search, replay, signals=signals,
                            on_game=lambda _index, positions, _blob: credit_game(positions), trace=profiler,
                        )
                    if not collection["games"]:
                        raise RuntimeError("the continuous self-play wave completed no games")
                else:
                    episodes, collection = _collect(pool, model, args, search, rng, evaluator=collection_evaluator,
                                                    signals=signals)
                    for episode in episodes:
                        replay.append(*episode)
                        credit_game(len(episode[0]))
                completed += collection["games"]
                # Probe the policy that generated the games. The frozen actor
                # stays independent of any in-flight learner updates.
                probe_model = leaf_runtime.agent.model if args.pipeline else model
                collection["fresh_value_loss"] = _fresh_value_loss(
                    probe_model, replay, replay.seen - previous_seen, device, amp=args.amp,
                    expansion=leaf_runtime.expansion if args.pipeline else None,
                )
                tail_started = perf_counter()
                losses = update(steps) if learner is None else learner.end_wave()
                tail_seconds = perf_counter() - tail_started
                pipeline_seconds = perf_counter() - wave_started
                if learner_profile is not None:
                    collection.setdefault("profile_ns", {}).update(learner_profile)
                collection.update(learner_tail_seconds=tail_seconds, pipeline_seconds=pipeline_seconds,
                                  pipeline_positions_per_second=collection["positions"] / pipeline_seconds,
                                  pipeline_simulations_per_second=collection["simulations"] / pipeline_seconds,
                                  pipeline_games_per_minute=60 * collection["games"] / pipeline_seconds)
                entry = {"wave": wave, "total_games": completed, "replay_size": replay.size,
                         "replay_window": replay.window, "replay_seen": replay.seen,
                         "replay_credit": float(credit.balance), "optimizer_steps": steps,
                         "lr": optimizer.param_groups[0]["lr"], **collection, **losses}
                improved = False
                if wave % args.eval_every == 0 or wave == args.waves:
                    evaluation = _evaluate(pool, selection_model, reference, args, search, args.eval_seed)
                    entry["selection"] = evaluation
                    score = _selection_score(evaluation, args.reference_weight)
                    entry["selection_score"] = score
                    if best_score is None or score > best_score:
                        best_score, best_weights = score, _cpu_weights(selection_model)
                        improved = True
                if device.type == "cuda":
                    entry["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    entry["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                entry["run_seconds"] = perf_counter() - started
                progress.append(entry)
                state = {
                    "version": 1, "contract": contract, "games": completed, "wave": wave, "progress": progress,
                    "credit": (credit.balance.numerator, credit.balance.denominator),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "reference_config": asdict(reference.config), "reference_weights": reference_weights,
                    "best_score": best_score, "best_weights": best_weights,
                    "replay_seen": replay.seen,
                }
                if heads is not None:
                    state["rollout_heads"] = heads.state_dict()
                if ema is not None:
                    state["ema_weights"] = _cpu_weights(ema)
                training = {"stage": "gumbel_az", "wave": wave}
                if args.keep_last:
                    snapshot = dict(training)
                    if "selection" in entry:
                        snapshot["selection"] = entry["selection"]
                    save_checkpoint(args.output_dir / f"wave-{wave:04d}.pt", selection_model, seed=args.seed,
                                    training=snapshot)
                if improved:
                    save_checkpoint(args.output_dir / "best.pt", selection_model, seed=args.seed,
                                    training={**training, "selection": entry["selection"]})
                save_checkpoint(args.output_dir / "last.pt", model, seed=args.seed,
                                training=training, training_state=state)
                _prune_waves(args.output_dir, args.keep_last)
                write_json(args.output_dir / "gumbel_az.json", {"config": metadata, "waves": progress})
                loss = f"loss={losses['loss']:.4f}" if steps else "replay warmup or credit accrual"
                print(f"Gumbel-AZ wave {wave}: games={completed} positions={collection['positions']} "
                      f"updates={steps} deep={collection['deep_fraction']:.1%} leaf_batch={collection['mean_leaf_batch']:.1f} "
                      f"{loss}", flush=True)

            if args.resume:
                best = max((entry for entry in progress if "selection" in entry),
                           key=lambda entry: _selection_score(entry["selection"], args.reference_weight))
                _restore_best(args.output_dir / "best.pt", selection_model, args.seed, best, best_weights)
            if args.final_eval:
                selection_model.load_state_dict(best_weights)
                report = _evaluate(pool, selection_model, reference, args, search, args.final_eval_seed)
                write_json(args.output_dir / "final_eval.json", report)
    finally:
        if replay_dir is not None:
            replay_dir.cleanup()


if __name__ == "__main__":
    main()
