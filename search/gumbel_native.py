"""Bridge native Gumbel waves to a single GPU owner."""

from dataclasses import dataclass
from random import Random

from agents.neural import NeuralDecision
from engine import LegalMask
from nn.native_inference import NativeEvaluator, measured

from .gumbel import SearchConfig, SearchResult


@dataclass(frozen=True)
class NativeSearchRequest:
    mask: LegalMask
    policy: NeuralDecision
    rng: Random
    config: SearchConfig
    search_rng: str = "mt19937"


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


def native_search_batch(backend, positions, requests, agent, telemetry=None, *, evaluator=None, double_buffer=False):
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
        config = request.config
        settings = (config.simulations, config.depth, config.candidates, config.value_weight,
                    config.gumbel_scale, config.q_norm == "minmax", config.turn_depth, config.c_visit,
                    config.c_scale, config.auto_candidates, config.determinization_pool)
        jobs.append((position, request.mask.bits, request.policy.probabilities, request.policy.value,
                     random_state, settings))
    profile = backend.profile
    scorer = evaluator if evaluator is not None else NativeEvaluator(agent, profile=profile)
    scorer.refresh_weights()
    encoding = backend.encoding_options(agent.model.config.color_entities)
    lanes = 2 if double_buffer and scorer.independent_batches and len(jobs) > 1 else 1
    searches = [
        measured(profile, "ffi_init_wall", backend.module.SearchBatch,
                 jobs[lane::lanes], agent.model.config.physics_enabled, profile is not None, **encoding)
        for lane in range(lanes)
    ]
    _run_waves(searches, scorer, telemetry, profile, double_buffer)

    by_lane = [measured(profile, "ffi_results_wall", search.results) for search in searches]
    if profile is not None:
        fields = ("determination_cpu", "step_cpu", "infoset_cpu", "leaf_encoding_wall")
        for search in searches:
            for field, time in zip(fields, search.timings_ns(), strict=True):
                profile[field] += time
    results = []
    for index, (request, (version, random_state, gaussian)) in enumerate(zip(requests, rng_states, strict=True)):
        action, policy, value, visits, max_depth, mean_depth, advanced = by_lane[index % lanes][index // lanes]
        request.rng.setstate((version, tuple(advanced) if advanced else random_state, gaussian))
        results.append(SearchResult(action, tuple(policy), value, tuple(visits), max_depth, mean_depth))
    return results
