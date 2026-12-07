"""Combine a neural policy, tactical overrides, and gated Gumbel search."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from engine import ACTION_COUNT, ActorObservation, LegalMask
from search.endgame import private_finish_cards, solve_endgame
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
                 search: SearchConfig = SearchConfig(), gate: GateConfig = GateConfig()) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown hybrid mode: {mode}")
        self.neural = neural
        self.mode = mode
        self.endgame_enabled = endgame
        self.search = search
        self.gate = gate
        self.rng = Random(seed)
        self.telemetry: Counter[str] = Counter()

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

    def plan(self, obs: ActorObservation, mask: LegalMask, policy: NeuralDecision) -> HybridDecision | tuple[str, ...]:
        self.telemetry["decisions"] += 1
        if self.mode == "system1" or mask.bits.bit_count() == 1:
            return HybridDecision(policy.action, policy.probabilities, policy.value)
        # A reserved finish must remain eligible for proof after a micro-step
        # or an opponent turn even if the learned horizon probability drops.
        attempted = self.endgame_enabled and (near_endgame(obs, policy, self.gate) or bool(private_finish_cards(obs)))
        if attempted:
            self.telemetry["endgame"] += 1
            tactic = solve_endgame(obs, mask)
            if tactic is not None:
                self.telemetry.update(("system2", "endgame_override", f"tactic:{tactic.reason}"))
                probs = tuple(float(action == tactic.action) for action in range(ACTION_COUNT))
                value = 1.0 if tactic.reason.startswith("forced") else policy.value
                return HybridDecision(tactic.action, probs, value, endgame=tactic.reason)
        reasons = ()
        if self.mode == "always":
            reasons = ("always",)
        elif self.mode == "gated":
            reasons = trigger_reasons(obs, mask, policy, self.gate)
        if attempted or reasons:
            self.telemetry["system2"] += 1
        if reasons:
            self.telemetry.update(("gumbel", *(f"gate:{reason}" for reason in reasons)))
            return reasons
        return HybridDecision(policy.action, policy.probabilities, policy.value)

    def finish_search(self, result: SearchResult, reasons: tuple[str, ...]) -> HybridDecision:
        self.telemetry["search_depth_sum"] += result.mean_depth * self.search.simulations
        self.telemetry["search_simulations"] += self.search.simulations
        self.telemetry["max_search_depth"] = max(self.telemetry["max_search_depth"], result.max_depth)
        return HybridDecision(result.action, result.probabilities, result.value, searched=True, reasons=reasons)
