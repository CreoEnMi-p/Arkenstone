"""Continuous Rust self-play and bulk replay ingestion."""

from collections import Counter
from struct import Struct
from time import perf_counter

import numpy as np
import torch

from engine import ACTION_COUNT
from nn.compact import COMPACT_BYTES
from nn.encoding import PHYSICS_WIDTH, PLAYER_START, RAW_WIDTH
from nn.models import HORIZONS
from nn.native_inference import measured
from search.gumbel_native import native_config

from .data import opponent_action_targets
from .signals import Signals

_HEADER = Struct("<4s4HqB")
_OWNERSHIP_FIELD = 1
_SEARCH_VALUE_FIELD = 2
_COMPACT_FIELD = 4


def replay_columns(blob, entity_rows, target=15, *, signals=Signals()):
    magic, turns0, turns1, hit0, hit1, score, winners = _HEADER.unpack_from(blob)
    offset = _HEADER.size
    extras = []
    token_field = ("tokens", "<f4", (entity_rows, RAW_WIDTH + PHYSICS_WIDTH))
    if magic == b"ASP2":
        if len(blob) == offset or blob[offset] & ~(_OWNERSHIP_FIELD | _SEARCH_VALUE_FIELD | _COMPACT_FIELD):
            raise ValueError("unsupported self-play replay fields")
        fields = blob[offset]
        offset += 1
        if fields & _COMPACT_FIELD:
            token_field = ("tokens", "u1", (COMPACT_BYTES,))
        if fields & _OWNERSHIP_FIELD:
            extras.append(("ownership", "i1", (PLAYER_START,)))
        if fields & _SEARCH_VALUE_FIELD:
            extras.append(("search_values", "<f4"))
    elif magic != b"ASP1":
        raise ValueError("unsupported self-play replay format")
    dtype = np.dtype([
        token_field,
        ("masks", "?", (ACTION_COUNT,)), ("policy", "<f4", (ACTION_COUNT,)),
        ("actions", "u1"), ("seat", "u1"), ("reached", "u1"), ("deep", "?"),
        ("turns", "<u2", (2,)), *extras,
    ])
    rows = np.frombuffer(blob, dtype=dtype, offset=offset)
    actor = rows["seat"]
    seats = np.column_stack((actor, 1 - actor))
    elapsed = np.take_along_axis(rows["turns"].astype(np.int32), seats, axis=1)
    hit = np.array([hit0, hit1])[seats]
    already = ((rows["reached"][:, None] >> seats) & 1).astype(bool)
    observed = hit != 65535
    deadlines = np.array(HORIZONS)
    targets = already[..., None] | (observed[..., None] & ((hit - elapsed)[..., None] <= deadlines))
    remaining = np.array([turns0, turns1])[seats] - elapsed
    valid = (already | observed)[..., None] | (remaining[..., None] >= deadlines)
    sign = 1 - 2 * actor.astype(np.int32)
    outcomes = (((winners >> actor) & 1).astype(np.float32) * 2 - 1) if winners else np.zeros(len(rows), np.float32)
    columns = {
        "tokens": rows["tokens"], "masks": rows["masks"], "actions": rows["actions"].astype(np.int64),
        "outcomes": outcomes, "horizons": targets.astype(np.float32), "horizon_valid": valid,
        "score_diffs": (score * sign / target).astype(np.float32),
    }
    if signals.ownership_weight:
        if "ownership" not in rows.dtype.names:
            raise ValueError("self-play replay is missing ownership targets; rebuild the Rust extension")
        columns["ownership"] = rows["ownership"]
    if signals.opp_policy_weight:
        columns["opp_actions"] = opponent_action_targets(actor, rows["actions"])
    if signals.search_value_weight:
        if "search_values" not in rows.dtype.names:
            raise ValueError("self-play replay is missing search values; rebuild the Rust extension")
        columns["search_values"] = rows["search_values"]
    columns.update(policy=rows["policy"], policy_mask=rows["deep"])
    return columns


def self_play_pool(backend, evaluator, specs, args, search, replay=None, *, on_game=None, signals=Signals(),
                   trace=None):
    model = evaluator.agent.model
    seeds = [(spec.seed, *((spec.learner_seed, spec.opponent_seed) if spec.learner_seat == 0
                               else (spec.opponent_seed, spec.learner_seed))) for spec in specs]
    pipeline = getattr(args, "pipeline", False)
    fields = dict(record_ownership=signals.ownership_weight, record_search_values=signals.search_value_weight,
                  record_fast_policy=signals.fast_policy_weight, compact=pipeline)

    def make_pool(slots, indices):
        settings = (slots, args.fast_simulations, native_config(search), args.deep_fraction,
                    args.wave_samples, 2048, args.endgame, model.config.physics_enabled, model.config.color_entities)
        return backend.module.SelfPlayPool(backend._catalog, [seeds[i] for i in indices], settings,
                                          **{name: True for name, weight in fields.items() if weight})

    counters = Counter()
    profile = Counter() if args.profile else None
    before_rows, before_valid = evaluator.inference_rows, evaluator.valid_rows
    if evaluator.agent.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(evaluator.agent.device)
    started = perf_counter()

    def recorded(count, leaves):
        roots = count - leaves
        counters.update(leaf_rows=leaves, leaf_batches=int(leaves > 0), inference_batches=1,
                        root_rows=roots, root_batches=int(roots > 0))
        counters["max_leaf_batch"] = max(counters["max_leaf_batch"], leaves)
        if trace is not None:
            trace.step()

    def consume(pool, indices):
        for index, positions, sims, depth, maximum, deep, blob in pool.take_completed():
            counters.update(positions=positions, simulations=sims, depth_sum=depth, deep=deep)
            counters["max_depth"] = max(counters["max_depth"], maximum)
            if blob is None:
                counters["truncated_games"] += 1
                continue
            counters["games"] += 1
            counters["rounds"] += min(_HEADER.unpack_from(blob)[1:3])
            if replay is not None:
                columns = replay_columns(blob, model.config.entity_rows, signals=signals)
                if len(columns["actions"]) != positions:
                    raise ValueError("completed native replay row count mismatch")
                measured(profile, "replay_append_wall", replay.append_columns, columns)
            if on_game is not None:
                on_game(indices[index], positions, blob)

    if pipeline:
        lanes = []
        for i, buffers in enumerate(evaluator.lanes[:len(seeds)]):
            indices = range(i, len(seeds), 2)
            slots = (args.pool_slots + 1 - i) // 2
            lanes.append((make_pool(slots, indices), indices, buffers))

        def submit(pending):
            pool, buffers, count = pending
            logits, values = measured(profile, "pool_inference_wall", evaluator.result, buffers, profile)
            leaves = measured(profile, "pool_submit_wall", pool.submit_compact, buffers.token_view, logits, values)
            recorded(count, leaves)

        pending = None
        while lanes:
            for pool, indices, buffers in lanes:
                count = measured(profile, "pool_prepare_wall", pool.next_compact_into,
                                 buffers.token_view, buffers.mask_view)
                if count:
                    evaluator.launch(buffers, count)
                if pending is not None:
                    submit(pending)
                pending = (pool, buffers, count) if count else None
                consume(pool, indices)
            lanes = [lane for lane in lanes if not lane[0].done()]
            # The final lane has no partner to prepare before its next batch.
            if pending is not None and len(lanes) < 2:
                submit(pending)
                pending = None
    else:
        indices = range(len(seeds))
        pool = make_pool(args.pool_slots, indices)
        while not pool.done():
            count = measured(profile, "pool_prepare_wall", pool.next_into, evaluator.token_view, evaluator.mask_view)
            if count:
                logits, values = measured(profile, "pool_inference_wall", evaluator.evaluate, count, profile=profile)
                leaves = measured(profile, "pool_submit_wall", pool.submit, evaluator.token_view, logits, values)
                recorded(count, leaves)
            consume(pool, indices)
    seconds = perf_counter() - started
    valid_rows = evaluator.valid_rows - before_valid
    inference_rows = evaluator.inference_rows - before_rows
    games, positions, sims = (counters[key] for key in ("games", "positions", "simulations"))
    return {
        "games": games, "truncated_games": counters["truncated_games"], "positions": positions, "seconds": seconds,
        "mean_rounds": counters["rounds"] / games if games else None,
        "games_per_second": games / seconds, "games_per_minute": games * 60 / seconds,
        "positions_per_second": positions / seconds, "simulations_per_second": sims / seconds, "simulations": sims,
        "deep_fraction": counters["deep"] / max(1, positions),
        "mean_root_batch": counters["root_rows"] / max(1, counters["root_batches"]),
        "mean_leaf_batch": counters["leaf_rows"] / max(1, counters["leaf_batches"]),
        "max_leaf_batch": counters["max_leaf_batch"], "max_depth": counters["max_depth"],
        "mean_depth": counters["depth_sum"] / max(1, sims),
        "padding_fraction": (inference_rows - valid_rows) / max(1, inference_rows),
        "inventory_validated_games": games + counters["truncated_games"],
        "inference_batches": counters["inference_batches"],
        "mean_inference_batch": inference_rows / max(1, counters["inference_batches"]),
        **({"profile_ns": dict(profile), "actor_observations_unpacked": 0} if profile is not None else {}),
        **({"peak_cuda_bytes": torch.cuda.max_memory_reserved(evaluator.agent.device)}
           if evaluator.agent.device.type == "cuda" else {}),
    }
