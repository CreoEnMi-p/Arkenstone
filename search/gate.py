"""Trigger lookahead from uncertainty, tactical pressure, and disagreement."""

from dataclasses import dataclass
from math import log

from agents import GreedyAgent
from agents.neural import NeuralDecision
from engine import ActorObservation, LegalMask


@dataclass(frozen=True)
class GateConfig:
    entropy_threshold: float = 0.78
    confidence_threshold: float = 0.60
    threat_score: int = 10
    threat_probability: float = 0.75
    disagreement_gap: float = 0.15

    def __post_init__(self) -> None:
        if any(not 0 <= value <= 1 for value in (self.entropy_threshold, self.confidence_threshold,
                                                  self.threat_probability, self.disagreement_gap)) or self.threat_score < 0:
            raise ValueError("gate probabilities must be in [0, 1] and threat score must be nonnegative")


def near_endgame(obs: ActorObservation, policy: NeuralDecision, config: GateConfig) -> bool:
    return (any(player.score >= config.threat_score for player in obs.players)
            or any(head[1] >= config.threat_probability for head in policy.horizon_probabilities))


def trigger_reasons(obs: ActorObservation, mask: LegalMask, policy: NeuralDecision, config: GateConfig) -> tuple[str, ...]:
    actions = tuple(mask.actions())
    if len(actions) < 2:
        return ()
    reasons = []
    top = max(actions, key=policy.probabilities.__getitem__)
    confidence = policy.probabilities[top]
    if policy.entropy / log(len(actions)) > config.entropy_threshold or confidence < config.confidence_threshold:
        reasons.append("uncertainty")
    if obs.players[1 - obs.viewer].score >= config.threat_score or policy.horizon_probabilities[1][1] >= config.threat_probability:
        reasons.append("opponent_threat")
    if confidence < 1:
        prior = GreedyAgent().select_action(obs, mask)
        if prior != top and confidence - policy.probabilities[prior] <= config.disagreement_gap:
            reasons.append("disagreement")
    return tuple(reasons)
