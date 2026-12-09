"""Bridge native Gumbel waves to a single GPU owner."""

from dataclasses import dataclass, field
from random import Random

from agents.neural import NeuralDecision
from engine import LegalMask
from nn.native_inference import NativeEvaluator, measured

from .gumbel import SearchConfig, SearchResult


@dataclass
class ReuseSession:
    tree: object = None
    played: list[int] = field(default_factory=list)

    def record(self, action: int) -> None:
        if self.tree is not None:
            self.played.append(action)

    def replace(self, tree) -> None:
        self.tree = tree
        self.played.clear()


@dataclass(frozen=True)
class NativeSearchRequest:
    mask: LegalMask
    policy: NeuralDecision
    rng: Random
    config: SearchConfig
    search_rng: str = "mt19937"
    reuse: ReuseSession | None = None


def _run_waves(searches, scorer, telemetry, profile, double_buffer):
    active = list(range(len(searches)))

    def prepare(lane):
        return measured(profile, "native_prepare_wall", searches[lane].next_batch)

    def submit(lane, result, count):
        measured(profile, "ffi_submit_wall", searches[lane].submit, *result)
        if telemetry is not None:
            width = scorer.batch_width(count)
            telemetry.update(leaf_batches=1, leaf_rows=count, inference_rows=width)
            telemetry["max_leaf_batch"] = max(telemetry["max_leaf_batch"], count)
            telemetry["max_inference_batch"] = max(telemetry["max_inference_batch"], width)

    # Both execution orders use independent roots. Between launches there is
    # at most one GPU job in flight, whose slot is not reused until its copy completes.
    while active:
        lane = active[0]
        wave = prepare(lane)
        if wave is None:
            active.pop(0)
            continue
        if not double_buffer or len(active) == 1:
            submit(lane, scorer.launch(*wave, lane=lane).result(), len(wave[0]))
            continue

        other = active[1]
        while wave is not None:
            flight = scorer.launch(*wave, lane=lane)
            try:
                following = prepare(other)
            finally:
                output = flight.result()
            submit(lane, output, len(wave[0]))
            if following is None:
                active = [lane]
                break
            lane, other, wave = other, lane, following


def native_config(config):
    base = (config.simulations, config.depth, config.candidates, config.value_weight,
            config.gumbel_scale, config.q_norm == "minmax", config.turn_depth, config.c_visit,
            config.c_scale, config.auto_candidates, config.determinization_pool)
    if config.progressive_widening or config.endgame_solver:
        return base, config.progressive_widening, config.endgame_solver
    return base


def _run_buffered(search, runtime, telemetry, profile):
    import numpy as np

    from engine import ACTION_COUNT

    while count := measured(profile, "native_prepare_wall", search.prepare_batch):
        logits = values = None
        if count > runtime.capacity:
            logits = np.empty((count, ACTION_COUNT), dtype=np.float32)
            values = np.empty(count, dtype=np.float32)
        for offset in range(0, count, runtime.capacity):
            size = min(runtime.capacity, count - offset)
            search.encode_pending(runtime.token_view, runtime.mask_view, offset)
            batch = runtime.evaluate(size)
            if logits is None:
                logits, values = batch
            else:
                logits[offset:offset + size], values[offset:offset + size] = batch
            if telemetry is not None:
                width = runtime.capacity if runtime.fixed else size
                telemetry.update(leaf_batches=1, leaf_rows=size, inference_rows=width)
                telemetry["max_leaf_batch"] = max(telemetry["max_leaf_batch"], size)
                telemetry["max_inference_batch"] = max(telemetry["max_inference_batch"], width)
        measured(profile, "ffi_submit_wall", search.submit, logits, values)


def native_search_batch(backend, positions, requests, agent, telemetry=None, *, evaluator=None, double_buffer=False, wave_samples=1, dominant_stop=False):
    sessions = [getattr(request, "reuse", None) for request in requests]
    use_reuse = any(session is not None for session in sessions)
    use_tuning = use_reuse or any(request.config.endgame_solver for request in requests)
    if any(request.config.tree_reuse != (session is not None)
           for request, session in zip(requests, sessions, strict=True)):
        raise ValueError("tree reuse requires a per-game, per-seat session")
    advanced = use_tuning or any(request.config.progressive_widening for request in requests)
    if advanced and not hasattr(backend.module.SearchBatch, "tuning"):
        raise RuntimeError("Search tuning requires the current Rust extension. "
                           "Install it with python -m pip install --upgrade ./rust")
    rng_states = [request.rng.getstate() for request in requests]
    jobs = []
    seed_source = None
    for index, (position, request, state) in enumerate(zip(positions, requests, rng_states, strict=True)):
        random_state = state[1]
        if getattr(request, "search_rng", "mt19937") == "xoshiro":
            # Commit the seed draw only after all waves succeed, as with MT.
            if seed_source is None:
                seed_source = Random(0)
            seed_source.setstate(state)
            random_state = seed_source.getrandbits(64)
            rng_states[index] = seed_source.getstate()
        settings = native_config(request.config)
        jobs.append((position, request.mask.bits, request.policy.probabilities, request.policy.value,
                     random_state, settings))
    profile = backend.profile
    scorer = evaluator if evaluator is not None else NativeEvaluator(agent, profile=profile)
    scorer.refresh_weights()
    runtime = getattr(scorer, "leaf_runtime", None)
    lanes = 2 if double_buffer and runtime is None and scorer.independent_batches and len(jobs) > 1 else 1
    options = backend.encoding_options(agent.model.config.color_entities)
    if wave_samples != 1 or dominant_stop:
        options.update(wave_samples=wave_samples, dominant_stop=dominant_stop)
    reuse = [None if session is None else (session.tree, session.played) for session in sessions]
    searches = [
        measured(profile, "ffi_init_wall", backend.module.SearchBatch,
                 jobs[lane::lanes], agent.model.config.physics_enabled, profile is not None, **options,
                 **({"reuse": reuse[lane::lanes]} if use_reuse else {}))
        for lane in range(lanes)
    ]
    if runtime is None:
        _run_waves(searches, scorer, telemetry, profile, double_buffer)
    else:
        _run_buffered(searches[0], runtime, telemetry, profile)

    by_lane = [measured(profile, "ffi_results_wall", search.results) for search in searches]
    tuning = [search.tuning() for search in searches] if use_tuning else None
    trees = [search.take_reuse() for search in searches] if use_reuse else None
    if profile is not None:
        fields = ("determination_cpu", "step_cpu", "infoset_cpu", "leaf_encoding_wall")
        for search in searches:
            for field, time in zip(fields, search.timings_ns(), strict=True):
                profile[field] += time
    results = []
    for index, (request, (version, random_state, gaussian)) in enumerate(zip(requests, rng_states, strict=True)):
        lane, slot = index % lanes, index // lanes
        action, policy, value, visits, max_depth, mean_depth, advanced = by_lane[lane][slot]
        attempted, tactic, hit = tuning[lane][slot] if tuning is not None else (False, None, False)
        request.rng.setstate((version, tuple(advanced) if advanced else random_state, gaussian))
        if sessions[index] is not None:
            sessions[index].replace(trees[lane][slot])
        results.append(SearchResult(action, tuple(policy), value, tuple(visits), max_depth, mean_depth,
                                    tactic=tactic, solver_attempted=attempted, tree_reuse_hit=hit))
    return results
