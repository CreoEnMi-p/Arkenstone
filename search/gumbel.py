"""Root sequential halving with batched information-set tree search."""

from dataclasses import dataclass, field
from math import exp, isfinite, log, sqrt
from random import Random

from agents.neural import NeuralAgent, NeuralDecision
from engine import ACTION_COUNT, ActorObservation, LegalMask, WorldState


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 16
    depth: int = 3
    candidates: int = 8
    value_weight: float = 1.0
    gumbel_scale: float = 0.0
    q_norm: str = "none"

    def __post_init__(self) -> None:
        if min(self.simulations, self.depth, self.candidates) < 1 or not (isfinite(self.value_weight) and self.value_weight > 0):
            raise ValueError("search needs positive simulations, depth, width, and value weight")
        if not isfinite(self.gumbel_scale) or self.gumbel_scale < 0:
            raise ValueError("Gumbel scale must be finite and nonnegative")
        if self.q_norm not in ("none", "minmax"):
            raise ValueError("Q normalization must be none or minmax")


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


@dataclass(slots=True)
class _Edge:
    prior: float = 0.0
    visits: int = 0
    total: float = 0.0
    pending: int = 0
    children: dict[ActorObservation, "_Node"] = field(default_factory=dict)

    def q(self, fallback: float) -> float:
        return self.total / self.visits if self.visits else fallback


@dataclass(eq=False, slots=True)
class _Node:
    actor: int
    edges: dict[int, _Edge] = field(default_factory=dict)
    value: float = 0.0

    def select(self) -> int:
        exploration = 1.5 * sqrt(1 + sum(edge.visits + edge.pending for edge in self.edges.values()))

        def puct(action: int) -> float:
            edge = self.edges[action]
            return edge.q(self.value) + exploration * edge.prior / (1 + edge.visits + edge.pending)

        return max(self.edges, key=puct)


@dataclass(slots=True)
class _Path:
    edges: list[tuple[int, _Edge]]
    actor: int
    leaf: _Node | None
    terminal: float = 0.0

    def backup(self) -> None:
        value = self.leaf.value if self.leaf is not None else self.terminal
        for actor, edge in self.edges:
            edge.pending -= 1
            edge.visits += 1
            # A discard or payment can keep the same actor for several edges.
            edge.total += value if actor == self.actor else -value


def _run_wave(
    obs: ActorObservation, actions: list[int], agent: NeuralAgent, rng: Random, depth: int, roots: dict[int, _Edge],
) -> None:
    paths = []
    frontier = {}
    for action in actions:
        world = WorldState.sample(obs, rng)
        actor = obs.viewer
        edges = []
        edge = roots[action]
        for ply in range(1, depth + 1):
            edges.append((actor, edge))
            edge.pending += 1
            world.step(action)
            if world.winners is not None:
                outcome = 0.0 if not world.winners else (1.0 if obs.viewer in world.winners else -1.0)
                paths.append(_Path(edges, obs.viewer, None, outcome))
                break

            actor = world.active_player
            observation = world.get_observation(actor)
            child = edge.children.get(observation)
            if child is None:
                child = edge.children[observation] = _Node(actor)
            if not child.edges or ply == depth:
                if not child.edges and child not in frontier:
                    frontier[child] = (observation, world.legal_mask())
                paths.append(_Path(edges, child.actor, child))
                break

            action = child.select()
            edge = child.edges[action]

    if frontier:
        prediction = agent.predict_observations(list(frontier.values()))
        for (child, (_, mask)), probabilities, value in zip(
            frontier.items(), prediction.logits.softmax(dim=-1).tolist(), prediction.value.tolist(), strict=True,
        ):
            child.edges = {action: _Edge(prior=probabilities[action]) for action in mask.actions()}
            child.value = value
    for path in paths:
        path.backup()


def _completed_q(roots: dict[int, _Edge], value: float, normalization: str) -> dict[int, float]:
    estimates = {action: edge.q(value) for action, edge in roots.items()}
    if normalization == "minmax":
        low = min(estimates.values())
        scale = max(0.05, max(estimates.values()) - low)
        return {action: (q - low) / scale for action, q in estimates.items()}
    return estimates


def gumbel_search(
    obs: ActorObservation, mask: LegalMask, policy: NeuralDecision, agent: NeuralAgent,
    rng: Random, config: SearchConfig = SearchConfig(),
) -> SearchResult:
    legal = tuple(mask.actions())
    if not legal:
        raise ValueError("cannot search a terminal observation")
    prior = {action: log(max(policy.probabilities[action], 1e-30)) for action in legal}
    perturbed = prior if config.gumbel_scale == 0 else {
        action: score - config.gumbel_scale * log(-log(max(rng.random(), 1e-30)))
        for action, score in prior.items()
    }
    width = min(config.candidates, len(legal), config.simulations)
    while _minimum_budget(width) > config.simulations:
        width -= 1
    active = sorted(legal, key=lambda action: -perturbed[action])[:width]
    roots = {action: _Edge() for action in legal}
    remaining = config.simulations

    while remaining:
        count = len(active)
        next_width = (count + 1) // 2
        rounds = (count - 1).bit_length()
        spend = remaining if count <= 2 else min(remaining - _minimum_budget(next_width),
                                                 max(count, remaining // rounds))
        paths = [active[index % count] for index in range(spend)]
        # Back up each batch before selecting the next wave. Processing an
        # entire round at once would revisit unexpanded nodes with stale values.
        batch = max(4, count)
        for offset in range(0, spend, batch):
            _run_wave(obs, paths[offset:offset + batch], agent, rng, config.depth, roots)
        remaining -= spend
        q = _completed_q(roots, policy.value, config.q_norm)
        if remaining:
            active.sort(key=lambda action: -(perturbed[action] + config.value_weight * q[action]))
            active = active[:next_width]

    logits = {action: prior[action] + config.value_weight * q[action] for action in legal}
    offset = max(logits.values())
    weights = {action: exp(logit - offset) for action, logit in logits.items()}
    total = sum(weights.values())
    chosen = max(active, key=lambda action: (roots[action].visits, perturbed[action] + config.value_weight * q[action]))
    return SearchResult(chosen, tuple(weights.get(action, 0.0) / total for action in range(ACTION_COUNT)),
                        roots[chosen].q(policy.value),
                        tuple(roots[action].visits if action in roots else 0 for action in range(ACTION_COUNT)))
