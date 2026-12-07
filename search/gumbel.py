"""Root sequential halving over independent, single-path determinizations."""

from dataclasses import dataclass
from math import exp, log
from random import Random

from agents.neural import NeuralAgent, NeuralDecision
from engine import ACTION_COUNT, ActorObservation, LegalMask, WorldState


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 16
    depth: int = 3
    candidates: int = 8
    value_weight: float = 3.0

    def __post_init__(self) -> None:
        if min(self.simulations, self.depth, self.candidates) < 1 or not self.value_weight > 0:
            raise ValueError("search needs positive simulations, depth, width, and value weight")


@dataclass(frozen=True)
class SearchResult:
    action: int
    probabilities: tuple[float, ...]
    value: float
    visits: tuple[int, ...]


def _minimum_budget(width: int) -> int:
    if width <= 2:
        return width
    return width + _minimum_budget((width + 1) // 2)


def _evaluate_paths(
    obs: ActorObservation, actions: list[int], agent: NeuralAgent, rng: Random, depth: int,
) -> list[float]:
    # Each path starts with a new deal. Its refills then follow that sample's deck.
    paths = [WorldState.sample(obs, rng) for _ in actions]
    values = [0.0] * len(paths)
    for path, action in zip(paths, actions):
        path.step(action)
    for level in range(1, depth + 1):
        outstanding = []
        for index, path in enumerate(paths):
            if path.winners is None:
                outstanding.append(index)
            else:
                values[index] = 0.0 if not path.winners else (1.0 if obs.viewer in path.winners else -1.0)
        if not outstanding:
            break
        leaves = [(paths[i].get_observation(paths[i].active_player), paths[i].legal_mask()) for i in outstanding]
        predicted = agent.predict_observations(leaves)
        if level == depth:
            for index, value in zip(outstanding, predicted.value.tolist()):
                values[index] = value if paths[index].active_player == obs.viewer else -value
        else:
            for index, action in zip(outstanding, predicted.logits.argmax(dim=-1).tolist()):
                paths[index].step(action)
    return values


def gumbel_search(
    obs: ActorObservation, mask: LegalMask, policy: NeuralDecision, agent: NeuralAgent,
    rng: Random, config: SearchConfig = SearchConfig(),
) -> SearchResult:
    legal = tuple(mask.actions())
    if not legal:
        raise ValueError("cannot search a terminal observation")
    prior = {action: log(max(policy.probabilities[action], 1e-30)) for action in legal}
    perturbed = {action: prior[action] - log(-log(max(rng.random(), 1e-30))) for action in legal}
    width = min(config.candidates, len(legal), config.simulations)
    while _minimum_budget(width) > config.simulations:
        width -= 1
    active = sorted(legal, key=lambda action: -perturbed[action])[:width]
    visits = [0] * ACTION_COUNT
    scores = [0.0] * ACTION_COUNT
    remaining = config.simulations

    def estimate(action: int) -> float:
        return scores[action] / visits[action] if visits[action] else policy.value

    while remaining:
        count = len(active)
        next_width = (count + 1) // 2
        rounds = (count - 1).bit_length()
        spend = remaining if count <= 2 else min(remaining - _minimum_budget(next_width),
                                                 max(count, remaining // rounds))
        quotient, extra = divmod(spend, count)
        paths = [action for index, action in enumerate(active) for _ in range(quotient + (index < extra))]
        for action, value in zip(paths, _evaluate_paths(obs, paths, agent, rng, config.depth)):
            scores[action] += value
            visits[action] += 1
        remaining -= spend
        active.sort(key=lambda action: -(perturbed[action] + config.value_weight * estimate(action)))
        active = active[:next_width]

    logits = {action: prior[action] + config.value_weight * estimate(action) for action in legal}
    offset = max(logits.values())
    weights = {action: exp(logit - offset) for action, logit in logits.items()}
    total = sum(weights.values())
    chosen = active[0]
    return SearchResult(chosen, tuple(weights.get(action, 0.0) / total for action in range(ACTION_COUNT)),
                        estimate(chosen), tuple(visits))
