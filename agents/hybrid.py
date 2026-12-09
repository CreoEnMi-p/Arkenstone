"""Combine a neural policy, tactical overrides, and gated Gumbel search."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from engine import ACTION_COUNT, ActorObservation, LegalMask
from search.endgame import Tactic, private_finish_cards, root_tactic, solve_endgame
from search.gate import GateConfig, near_endgame, trigger_reasons
from search.gumbel import SearchConfig, SearchResult, gumbel_search

from .neural import NeuralAgent, NeuralDecision

MODES = ("system1", "endgame", "gated", "always")


@dataclass(frozen=True)
class HybridDecision:
    action: int
    probabilities: tuple[float, ...]
    value: float
    searched: bool = False
    endgame: str | None = None
    reasons: tuple[str, ...] = ()


class HybridAgent:
    def __init__(self, neural: NeuralAgent, *, seed: int = 0, mode: str = "gated", endgame: bool = True,
                 search: SearchConfig = SearchConfig(), gate: GateConfig = GateConfig(),
                 wave_samples: int = 1, dominant_stop: bool = False) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown hybrid mode: {mode}")
        self.neural = neural
        self.mode = mode
        self.endgame_enabled = endgame
        self.search = search
        self.wave_samples = wave_samples
        self.dominant_stop = dominant_stop
        self.gate = gate
        self.rng = Random(seed)
        self.telemetry: Counter[str] = Counter()
        self.reuse = None
        if search.tree_reuse:
            from search.gumbel_native import ReuseSession

            self.reuse = ReuseSession()

    def select_action(self, obs: ActorObservation, legal_mask: LegalMask) -> int:
        if legal_mask.bits.bit_count() == 1:
            self.telemetry["decisions"] += 1
            return next(legal_mask.actions())
        if self.mode == "system1":
            self.telemetry["decisions"] += 1
            return self.neural.select_action(obs, legal_mask)
        return self.decide(obs, legal_mask).action

    def decide(self, obs: ActorObservation, mask: LegalMask, policy: NeuralDecision | None = None) -> HybridDecision:
        policy = policy if policy is not None else self.neural.decide(obs, mask)
        planned = self.plan(obs, mask, policy)
        if isinstance(planned, HybridDecision):
            return planned
        result = gumbel_search(obs, mask, policy, self.neural, self.rng, self.search)
        return self.finish_search(result, planned)

    def plan(self, obs: ActorObservation | None, mask: LegalMask, policy: NeuralDecision, *,
             native_position=None) -> HybridDecision | tuple[str, ...]:
        self.telemetry["decisions"] += 1
        if self.mode == "system1" or mask.bits.bit_count() == 1:
            return HybridDecision(policy.action, policy.probabilities, policy.value)
        # A reserved finish must remain eligible for proof after a micro-step
        # or an opponent turn even if the learned horizon probability drops.
        attempted = False
        horizon = tuple(head[1] for head in policy.horizon_probabilities)
        if self.endgame_enabled and not self.search.endgame_solver:
            attempted = (near_endgame(obs, policy, self.gate) or bool(private_finish_cards(obs))
                         if native_position is None else
                         native_position.endgame_candidate(horizon, self.gate.threat_score, self.gate.threat_probability))
        if attempted:
            self.telemetry["endgame"] += 1
            if native_position is None:
                tactic = solve_endgame(obs, mask)
            else:
                result = native_position.solve_endgame(mask.bits)
                tactic = Tactic(*result) if result is not None else None
            if tactic is not None:
                return self._direct_tactic(tactic, policy.value)
        reasons = ()
        if self.mode == "always":
            reasons = ("always",)
        elif self.mode == "gated":
            if native_position is None:
                reasons = trigger_reasons(obs, mask, policy, self.gate)
            else:
                config = self.gate
                reasons = tuple(native_position.gate_reasons(
                    mask.bits, policy.probabilities, policy.entropy, horizon[1],
                    (config.entropy_threshold, config.confidence_threshold, config.threat_score,
                     config.threat_probability, config.disagreement_gap),
                ))
        if self.search.endgame_solver and not reasons:
            if native_position is None:
                attempted, tactic = root_tactic(obs, mask)
            else:
                attempted, result = native_position.root_tactic(mask.bits)
                tactic = Tactic(*result) if result is not None else None
            if attempted:
                self.telemetry["endgame"] += 1
            if tactic is not None:
                return self._direct_tactic(tactic, policy.value)
        if attempted or reasons:
            self.telemetry["system2"] += 1
        if reasons:
            self.telemetry.update(("gumbel", *(f"gate:{reason}" for reason in reasons)))
            return reasons
        return HybridDecision(policy.action, policy.probabilities, policy.value)

    def _direct_tactic(self, tactic: Tactic, policy_value: float) -> HybridDecision:
        self.telemetry.update(("system2", "endgame_override", f"tactic:{tactic.reason}"))
        probs = tuple(float(action == tactic.action) for action in range(ACTION_COUNT))
        value = 1.0 if tactic.reason.startswith("forced") else policy_value
        return HybridDecision(tactic.action, probs, value, endgame=tactic.reason)

    def finish_search(self, result: SearchResult, reasons: tuple[str, ...]) -> HybridDecision:
        if result.solver_attempted:
            self.telemetry["endgame"] += 1
        if result.tactic is not None:
            self.telemetry.update(("endgame_override", f"tactic:{result.tactic}"))
            self.telemetry["gumbel"] -= 1
            return HybridDecision(result.action, result.probabilities, result.value, endgame=result.tactic)
        if self.reuse is not None:
            self.telemetry.update(tree_reuse_searches=1, tree_reuse_hits=result.tree_reuse_hit)
        simulations = sum(result.visits)
        self.telemetry["search_depth_sum"] += result.mean_depth * simulations
        self.telemetry["search_simulations"] += simulations
        self.telemetry["max_search_depth"] = max(self.telemetry["max_search_depth"], result.max_depth)
        return HybridDecision(result.action, result.probabilities, result.value, searched=True, reasons=reasons)
