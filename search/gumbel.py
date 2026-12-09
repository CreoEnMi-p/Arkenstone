"""Batched information-set Gumbel AlphaZero for two-player games."""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from math import exp, isfinite, isqrt, log
from random import Random

from agents.neural import NeuralAgent, NeuralDecision
from engine import ACTION_COUNT, ActorObservation, LegalMask, WorldState
from features.plans import plan_position
from .endgame import root_tactic


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 16
    depth: int | None = None  # Legacy micro-step cap.
    candidates: int | None = None
    value_weight: float = 1.0  # Legacy multiplier on the Q transform.
    gumbel_scale: float = 0.0
    q_norm: str = "none"
    turn_depth: int | None = None
    c_visit: float = 50.0
    c_scale: float = 1.0
    plan_prior_weight: float = 0.0  # Deprecated static search-prior experiment.
    auto_candidates: bool = False
    determinization_pool: int = 0
    progressive_widening: bool = False
    tree_reuse: bool = False
    endgame_solver: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.plan_prior_weight) or self.plan_prior_weight < 0:
            raise ValueError("plan prior weight must be finite and nonnegative")
        if self.simulations < 1 or any(cap is not None and cap < 1
                                      for cap in (self.depth, self.candidates, self.turn_depth)):
            raise ValueError("search budgets and caps must be positive")
        for value in (self.value_weight, self.c_visit, self.c_scale, self.gumbel_scale):
            if not isfinite(value) or value < 0:
                raise ValueError("search weights must be finite and nonnegative")
        if self.value_weight == 0:
            raise ValueError("value_weight must be positive")
        if self.determinization_pool < 0:
            raise ValueError("determinization_pool must be nonnegative")
        if self.progressive_widening and not self.determinization_pool:
            raise ValueError("progressive widening requires a positive determinization pool")
        if self.q_norm not in ("none", "minmax"):
            raise ValueError("Q normalization must be none or minmax")

    @property
    def candidate_cap(self) -> int | None:
        if self.candidates is None and self.auto_candidates:
            return max(2, 2 * (self.simulations.bit_length() - 2))
        return self.candidates


@dataclass(frozen=True)
class SearchRequest:
    observation: ActorObservation
    mask: LegalMask
    policy: NeuralDecision
    rng: Random
    config: SearchConfig = SearchConfig()


@dataclass(frozen=True)
class SearchResult:
    action: int
    probabilities: tuple[float, ...]
    value: float
    visits: tuple[int, ...]
    max_depth: int
    mean_depth: float
    tactic: str | None = None
    solver_attempted: bool = False
    tree_reuse_hit: bool = False


def tactic_result(action: int, reason: str, value: float) -> SearchResult:
    return SearchResult(action, tuple(float(i == action) for i in range(ACTION_COUNT)),
                        1.0 if reason.startswith("forced") else _value(value),
                        (0,) * ACTION_COUNT, 0, 0.0, reason, True)


def _minimum_budget(width: int) -> int:
    if width <= 2:
        return width
    return width + _minimum_budget((width + 1) // 2)


def _value(value: float) -> float:
    if not isfinite(value):
        raise ValueError("search value must be finite")
    return max(-1.0, min(1.0, value))


def _softmax(logits: dict[int, float]) -> dict[int, float]:
    offset = max(logits.values())
    weights = {action: exp(logit - offset) for action, logit in logits.items()}
    total = sum(weights.values())
    return {action: weight / total for action, weight in weights.items()}


def _guided_priors(logits, obs, mask, weight, plan):
    if not weight:
        return _softmax(logits)
    scores = {}
    for candidate in plan_position(obs, mask, plan)[0].candidates:
        action = candidate.route.first
        scores[action] = max(scores.get(action, 0.0), candidate.score)
    prior = _softmax({action: logit + weight * scores.get(action, 0.0) for action, logit in logits.items()})
    # Reserve mass for actions the static beam did not cover.
    floor = 0.05 / len(prior)
    return {action: 0.95 * probability + floor for action, probability in prior.items()}


@dataclass(slots=True)
class _Edge:
    prior: float = 0.0
    visits: int = 0
    total: float = 0.0
    pending: int = 0
    refills: set[int] | None = None

    def q(self, fallback: float) -> float:
        return self.total / self.visits if self.visits else fallback


def _completed_q(edges: dict[int, _Edge], value: float) -> dict[int, float]:
    visited = [edge for edge in edges.values() if edge.visits]
    count = sum(edge.visits for edge in visited)
    mass = sum(edge.prior for edge in visited)
    if count:
        mean = (sum(edge.prior * edge.q(value) for edge in visited) / mass if mass
                else sum(edge.total for edge in visited) / count)
        value = (value + count * mean) / (1 + count)
    return {action: edge.q(value) for action, edge in edges.items()}


def _scaled_q(edges: dict[int, _Edge], value: float, config: SearchConfig) -> dict[int, float]:
    estimates = _completed_q(edges, value)
    if config.q_norm == "minmax":
        low, high = min(estimates.values()), max(estimates.values())
        # Normalize into [-1, 1] without amplifying near-identical values.
        spread = max(0.05, high - low)
        center = (low + high) / 2
        estimates = {action: 2 * (q - center) / spread for action, q in estimates.items()}
    scale = config.value_weight * config.c_scale * (config.c_visit + max(edge.visits for edge in edges.values()))
    return {action: scale * q for action, q in estimates.items()}


@dataclass(eq=False, slots=True)
class _Node:
    edges: dict[int, _Edge] = field(default_factory=dict)
    logits: dict[int, float] = field(default_factory=dict)
    value: float = 0.0

    def select(self, config: SearchConfig) -> int:
        delta = _scaled_q(self.edges, self.value, config)
        improved = _softmax({action: logit + delta[action] for action, logit in self.logits.items()})
        total = 1 + sum(edge.visits + edge.pending for edge in self.edges.values())
        return max(improved, key=lambda action: improved[action] -
                   (self.edges[action].visits + self.edges[action].pending) / total)


@dataclass(slots=True)
class _PublicHistory:
    branches: dict[tuple[int, ActorObservation], "_PublicHistory"] = field(default_factory=dict)
    nodes: dict[ActorObservation, _Node] = field(default_factory=dict)

    def advance(self, action: int, observation: ActorObservation) -> "_PublicHistory":
        # Record the public move and outcome. The observation already redacts
        # other players' hidden reserves, so mask the current viewer's as well.
        viewer = observation.viewer
        player = observation.players[viewer]
        if any(reserve.hidden for reserve in player.reserves):
            players = list(observation.players)
            players[viewer] = replace(player, reserves=tuple(
                replace(reserve, card=None) if reserve.hidden else reserve for reserve in player.reserves
            ))
            observation = replace(observation, players=tuple(players))
        key = action, observation
        branch = self.branches.get(key)
        if branch is None:
            branch = self.branches[key] = _PublicHistory()
        return branch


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
            # Payment, discards and noble choice may keep the same actor.
            edge.total += value if actor == self.actor else -value


@dataclass(slots=True)
class _Root:
    request: SearchRequest
    edges: dict[int, _Edge] = field(init=False)
    prior: dict[int, float] = field(init=False)
    perturbed: dict[int, float] = field(init=False)
    history: _PublicHistory = field(default_factory=_PublicHistory, init=False)
    worlds: list[WorldState] = field(default_factory=list, init=False)
    winner: int | None = None
    depth_sum: int = 0
    max_depth: int = 0

    def __post_init__(self) -> None:
        obs, mask, policy, rng, config = (self.request.observation, self.request.mask, self.request.policy,
                                          self.request.rng, self.request.config)
        if not mask.bits or obs.viewer != obs.active_player or obs.rules.player_count != 2:
            raise ValueError("search requires an active, nonterminal two-player observation")
        self.edges = {action: _Edge(prior=policy.probabilities[action]) for action in mask.actions()}
        self.prior = {action: log(max(edge.prior, 1e-30)) for action, edge in self.edges.items()}
        self.perturbed = self.prior if config.gumbel_scale == 0 else {
            action: score - config.gumbel_scale * log(-log(max(rng.random(), 1e-30)))
            for action, score in self.prior.items()
        }

    def _q(self) -> dict[int, float]:
        return _scaled_q(self.edges, _value(self.request.policy.value), self.request.config)

    def waves(self) -> Iterator[list[int]]:
        config = self.request.config
        remaining = config.simulations
        width = min(config.candidate_cap or len(self.edges), len(self.edges), remaining)
        while _minimum_budget(width) > remaining:
            width -= 1
        active = sorted(self.edges, key=lambda action: -self.perturbed[action])[:width]
        while len(active) > 1:
            count = len(active)
            survivors = (count + 1) // 2
            rounds = (count - 1).bit_length()
            reserve = _minimum_budget(survivors) if count > 2 else 0
            visits = min((remaining - reserve) // count, max(1, remaining // (count * rounds)))
            for _ in range(visits):
                yield active
            remaining -= visits * count
            q = self._q()
            active = sorted(active, key=lambda action: -(self.perturbed[action] + q[action]))[:survivors]
        self.winner = active[0]
        # Spend indivisible budget on the winner after the equal-visit comparison.
        for _ in range(remaining):
            yield active

    def simulate(self, action: int, frontier: dict[_Node, tuple[ActorObservation, LegalMask, float]]) -> _Path:
        request = self.request
        obs, config = request.observation, request.config
        history = self.history
        edges = []
        edge = self.edges[action]
        if config.determinization_pool:
            # Equal-visit root comparisons use the same sequence of worlds.
            slot = (edge.visits + edge.pending) % config.determinization_pool
            if slot == len(self.worlds):
                self.worlds.append(WorldState.sample(obs, request.rng))
            world = self.worlds[slot].clone()
        else:
            world = WorldState.sample(obs, request.rng)
        while True:
            edges.append((world.active_player, edge))
            edge.pending += 1
            market = world.market.copy() if config.progressive_widening else None
            world.step(action)
            depth = len(edges)
            if world.winners is not None:
                outcome = 0.0 if not world.winners else (1.0 if obs.viewer in world.winners else -1.0)
                path = _Path(edges, obs.viewer, None, outcome)
                break
            actor = world.active_player
            observation = world.get_observation(actor)
            refill = next((card.id for before, card in zip(market, world.market, strict=True)
                           if card is not None and card != before), None) if market is not None else None
            expand = True
            if refill is not None:
                if edge.refills is None:
                    edge.refills = set()
                if refill not in edge.refills:
                    expand = len(edge.refills) < isqrt(edge.visits + edge.pending)
                    if expand:
                        edge.refills.add(refill)
            # Evaluate every sampled outcome. Novel outcomes beyond the cap
            # contribute a leaf value without growing a persistent branch.
            history = history.advance(action, observation) if expand else _PublicHistory()
            # At this public history, share stats exactly when the actor's
            # own observations agree, regardless of the preceding actor's hand.
            child = history.nodes.get(observation)
            if child is None:
                child = history.nodes[observation] = _Node()
                frontier[child] = (observation, world.legal_mask(), config.plan_prior_weight)
            if (not child.edges or depth == config.depth or
                    world.turn - obs.turn == config.turn_depth):
                path = _Path(edges, actor, child)
                break
            action = child.select(config)
            edge = child.edges[action]
        self.depth_sum += depth
        self.max_depth = max(self.max_depth, depth)
        return path

    def result(self) -> SearchResult:
        action = self.winner
        assert action is not None
        q = self._q()
        policy = _softmax({a: prior + q[a] for a, prior in self.prior.items()})
        return SearchResult(action, tuple(policy.get(a, 0.0) for a in range(ACTION_COUNT)),
                            self.edges[action].q(_value(self.request.policy.value)),
                            tuple(self.edges[a].visits if a in self.edges else 0 for a in range(ACTION_COUNT)),
                            self.max_depth, self.depth_sum / self.request.config.simulations)


def gumbel_search_batch(
    requests: Sequence[SearchRequest], agent: NeuralAgent, telemetry: Counter | None = None,
) -> list[SearchResult]:
    roots = []
    results = {}
    attempted = set()
    for index, request in enumerate(requests):
        if request.config.tree_reuse:
            raise ValueError("tree reuse requires an ongoing Rust Arena game")
        if request.config.endgame_solver:
            eligible, tactic = root_tactic(request.observation, request.mask)
            if eligible:
                attempted.add(index)
            if tactic is not None:
                results[index] = tactic_result(tactic.action, tactic.reason, request.policy.value)
                continue
        weight = request.config.plan_prior_weight
        if weight:
            logits = {a: log(max(request.policy.probabilities[a], 1e-30)) for a in request.mask.actions()}
            prior = _guided_priors(logits, request.observation, request.mask, weight, agent.model.config.plan_config)
            policy = replace(request.policy, probabilities=tuple(prior.get(a, 0.0) for a in range(ACTION_COUNT)))
            request = replace(request, policy=policy)
        roots.append((index, _Root(request)))
    running = [(root, root.waves()) for _, root in roots]
    while running:
        frontier = {}
        paths = []
        following = []
        for root, waves in running:
            actions = next(waves, None)
            if actions is not None:
                following.append((root, waves))
                paths.extend(root.simulate(action, frontier) for action in actions)
        if frontier:
            prediction = agent.predict_observations([(obs, mask) for obs, mask, _ in frontier.values()])
            if telemetry is not None:
                telemetry.update(leaf_batches=1, leaf_rows=len(frontier))
                telemetry["max_leaf_batch"] = max(telemetry["max_leaf_batch"], len(frontier))
            for (child, (obs, mask, weight)), logits, value in zip(
                frontier.items(), prediction.logits.float().tolist(), prediction.value.tolist(), strict=True,
            ):
                legal = tuple(mask.actions())
                high = max(logits[action] for action in legal)
                child.logits = {action: max(logits[action] - high, -70.0) for action in legal}
                prior = _guided_priors(child.logits, obs, mask, weight,
                                       agent.model.config.plan_config if weight else None)
                if weight:
                    child.logits = {action: log(probability) for action, probability in prior.items()}
                child.edges = {action: _Edge(prior=probability) for action, probability in prior.items()}
                child.value = _value(value)
        for path in paths:
            path.backup()
        running = following
    for index, root in roots:
        results[index] = replace(root.result(), solver_attempted=index in attempted)
    return [results[index] for index in range(len(requests))]


def gumbel_search(
    obs: ActorObservation, mask: LegalMask, policy: NeuralDecision, agent: NeuralAgent,
    rng: Random, config: SearchConfig = SearchConfig(),
) -> SearchResult:
    return gumbel_search_batch([SearchRequest(obs, mask, policy, rng, config)], agent)[0]
