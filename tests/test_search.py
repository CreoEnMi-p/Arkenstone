from dataclasses import replace
from math import isfinite
from random import Random

import pytest

torch = pytest.importorskip("torch")

from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent, NeuralDecision
from engine import ACTION_COUNT, Action, Card, Catalog, LegalMask, Noble, Phase, Rules, WorldState
from engine.actions import TAKE_SETS
from engine.native import NativeBackend, load_native
from engine.state import ReservedCard
from eval.batch import choose_batch
from nn.models import ModelConfig, Prediction, build_model
import search.gumbel as mcts
from search.endgame import solve_endgame
from search.gate import GateConfig, trigger_reasons
from search.gumbel import SearchConfig, gumbel_search
from search.gumbel_native import NativeSearchRequest, native_search_batch


@pytest.fixture(autouse=True)
def _one_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _agent():
    torch.manual_seed(7)
    return NeuralAgent(build_model(ModelConfig(use_domain_physics=False, d_model=16, n_layers=1)))


def _card(identifier, points, cost=(0,) * 5, color=0, level=1):
    return Card(identifier, level, points, color, cost)


def _position(cards, scores, *, first=0, nobles=()):
    world = WorldState.new(Catalog(tuple(cards), tuple(nobles)), seed=3, first_player=first)
    world.active_player = 0
    for player, score in zip(world.players, scores):
        player.score = score
    return world


def _solve(world):
    obs, mask = world.get_observation(world.active_player), world.legal_mask()
    expected = solve_endgame(obs, mask)
    native = load_native("auto")
    if native is not None:
        position = NativeBackend(native, obs.catalog).pack(obs)
        for proven_only in (False, True):
            tactic = solve_endgame(obs, mask, proven_only=True) if proven_only else expected
            assert position.solve_endgame(mask.bits, proven_only=proven_only) == (
                None if tactic is None else (tactic.action, tactic.reason)
            )
    return expected


@pytest.mark.parametrize("first", [0, 1])
def test_buy_and_noble_are_a_proven_win_from_either_seat(first):
    card = _card(1, 1)
    noble = Noble(1, 3, (1, 0, 0, 0, 0))
    world = _position([card], (11, 14), first=first, nobles=[noble])
    tactic = _solve(world)
    assert (tactic.action, tactic.reason) == (Action.BUY_MARKET, "forced_win")
    world.step(tactic.action)
    assert world.players[0].score == 15
    if first == 0:
        assert world.winners is None
        world.step(next(world.legal_mask().actions()))
    assert world.winners == (0,)


def test_first_seat_cannot_claim_a_win_if_an_unknown_refill_can_refute_it():
    winner = _card(1, 1)
    refutation = _card(2, 5)
    fillers = [_card(i, 0, (12,) * 5) for i in range(3, 6)]
    world = _position([winner, refutation, *fillers], (14, 14))
    world.market[:4] = [winner, *fillers]
    world.decks[0] = [refutation]
    tactic = _solve(world)
    assert tactic is None or tactic.reason != "forced_win"
    world.step(Action.BUY_MARKET)
    world.step(Action.BUY_MARKET)
    assert world.winners == (1,)


def test_same_score_and_purchase_count_is_a_draw_in_the_last_seat():
    card = _card(1, 1)
    purchased = _card(2, 15)
    world = _position([card, purchased], (14, 15), first=1)
    world.players[1].purchased.append(purchased)
    world.market[:4] = [card, None, None, None]
    assert _solve(world) is None
    world.step(Action.BUY_MARKET)
    assert world.winners == ()


def test_reserving_a_public_card_blocks_the_opponents_final_purchase():
    target = _card(1, 3, (0, 0, 0, 2, 0))
    world = _position([target], (10, 13))
    world.players[1].tokens[3] = 2
    world.bank[3] -= 2
    tactic = _solve(world)
    assert (tactic.action, tactic.reason) == (Action.RESERVE_MARKET, "block_purchase")
    assert solve_endgame(world.get_observation(0), world.legal_mask(), proven_only=True) is None
    world.step(tactic.action)
    assert not world.legal_mask()[Action.BUY_MARKET]


@pytest.mark.parametrize("v1", [False, True])
@pytest.mark.parametrize("scenario", ["win", "draw", "tiebreak", "refill", "defend", "two_turns"])
def test_root_endgame_solver_respects_final_reply_and_legal_mask(v1, scenario):
    if scenario == "defend":
        target = _card(1, 3, (0, 0, 0, 2, 0))
        world = _position([target], (10, 13))
        world.players[1].tokens[3] = 2
        world.bank[3] -= 2
        expected = (Action.RESERVE_MARKET, "block_purchase")
    elif scenario == "refill":
        winner, refutation = _card(1, 1), _card(2, 5)
        fillers = [_card(i, 0, (12,) * 5) for i in range(3, 6)]
        world = _position([winner, refutation, *fillers], (14, 14))
        world.market[:4] = [winner, *fillers]
        world.decks[0][:] = [refutation]
        expected = None
    elif scenario in ("draw", "tiebreak"):
        card, claimed, extra = _card(1, 1), _card(2, 15), _card(3, 0)
        world = _position([card, claimed, extra], (14, 15), first=1)
        world.players[1].purchased[:] = [claimed] if scenario == "draw" else [claimed, extra]
        world.market[:4] = [card, None, extra if scenario == "draw" else None, None]
        expected = (Action.BUY_MARKET, "block_purchase" if scenario == "draw" else "forced_win")
    elif scenario == "two_turns":
        card = _card(1, 3, (1, 0, 0, 0, 0))
        world = _position([card], (12, 10), first=1)
        world.market[0] = None
        world.players[0].reserves.append(ReservedCard(card, True))
        expected = (next(i for i, colors in enumerate(TAKE_SETS) if len(colors) == 3 and 0 in colors), "forced_two_turns")
    else:
        small, big = _card(1, 1), _card(2, 3)
        world = _position([small, big], (14, 13), first=1)
        world.market[:4] = [small, big, None, None]
        expected = (Action.BUY_MARKET + 1, "forced_win")
    world.rules = replace(world.rules, splendor_zero_v1=v1)
    mask = world.legal_mask()
    obs = world.get_observation(0)
    neural = _agent()
    policy = neural.decide(obs, mask)
    config = SearchConfig(16, endgame_solver=True)
    result = gumbel_search(obs, mask, policy, neural, Random(74), config)
    assert result.solver_attempted and mask[result.action]
    assert (None if result.tactic is None else (result.action, result.tactic)) == expected
    assert sum(result.visits) == (0 if expected else config.simulations)
    assert all(result.probabilities[i] == result.visits[i] == 0 for i in range(ACTION_COUNT) if not mask[i])
    if not v1:
        native = NativeBackend(load_native("rust"), obs.catalog)
        actual = native_search_batch(native, [native.pack(obs)],
                                     [NativeSearchRequest(mask, policy, Random(74), config)], neural)[0]
        assert actual.solver_attempted and mask[actual.action]
        assert (None if actual.tactic is None else (actual.action, actual.tactic)) == expected
        assert sum(actual.visits) == sum(result.visits)
    if scenario in ("draw", "tiebreak"):
        world.step(result.action)
        assert world.winners == (() if scenario == "draw" else (0,))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(("mode", "gate_fires"), [("endgame", False), ("gated", False), ("gated", True)])
@pytest.mark.parametrize("winning", [False, True])
def test_arena_endgame_solver_preserves_search_gates(native, mode, gate_fires, winning, monkeypatch):
    world = _position([_card(1, 3 if winning else 1)], (12, 0), first=1)
    obs, mask = world.get_observation(0), world.legal_mask()
    policy_action = next(mask.actions())
    assert policy_action != Action.BUY_MARKET
    policy = NeuralDecision(policy_action, tuple(float(i == policy_action) for i in range(ACTION_COUNT)),
                            0.0, 0.25, ((0.0, 0.0), (0.0, 0.0)), 0.0)
    neural = _agent()
    monkeypatch.setattr(neural, "describe", lambda *_: policy)
    agent = HybridAgent(neural, mode=mode, endgame=False,
                        search=SearchConfig(8, endgame_solver=True),
                        gate=GateConfig(threat_score=0 if gate_fires else 20))
    backend = NativeBackend(load_native("rust"), world.catalog) if native else None
    row = (agent, None, mask, backend.pack(obs)) if native else (agent, obs, mask, None)
    [action] = choose_batch([row], backend, None, {})
    counts = agent.telemetry

    assert mask[action] and counts["endgame"] == 1
    assert counts["gate:endgame_solver"] == 0
    if winning:
        assert action == Action.BUY_MARKET and counts["tactic:forced_win"] == 1
        assert counts["endgame_override"] == 1
    elif not gate_fires:
        assert action == policy_action and counts["endgame_override"] == 0
    searched = gate_fires and not winning
    assert counts["gumbel"] == int(searched)
    assert counts["search_simulations"] == (8 if searched else 0)
    assert counts["system2"] == 1


def test_taking_last_needed_gem_blocks_a_two_turn_public_race():
    target = _card(1, 3, (2, 0, 0, 4, 0))
    reserves = [_card(i, 0, (12,) * 5, level=2) for i in range(2, 8)]
    world = _position([target, *reserves], (10, 12))
    world.market[4:8] = [None] * 4
    world.decks[1].clear()
    for seat, player in enumerate(world.players):
        player.reserves[:] = [ReservedCard(card, False) for card in reserves[3 * seat:3 * seat + 3]]
    world.players[0].tokens[0] = 2
    world.players[1].tokens[0] = 1
    world.players[1].tokens[3] = 4
    world.bank[0], world.bank[3] = 1, 0
    tactic = _solve(world)
    assert tactic.reason == "block_race"
    assert tactic.action < Action.TAKE_DOUBLE and 0 in TAKE_SETS[tactic.action]
    world.step(tactic.action)
    assert world.bank[0] == 0


def test_last_seat_can_prepare_a_guaranteed_private_purchase():
    card = _card(1, 4, (1, 0, 0, 0, 0))
    world = _position([card], (11, 10), first=1)
    world.market[0] = None
    world.players[0].reserves.append(ReservedCard(card, True))
    tactic = _solve(world)
    assert tactic.reason == "forced_two_turns"
    world.step(tactic.action)
    world.step(next(world.legal_mask().actions()))
    assert world.legal_mask()[Action.BUY_RESERVED]


def test_hybrid_preserves_a_two_turn_win_through_discards_and_the_next_turn():
    card = _card(1, 4, (1, 0, 0, 0, 0))
    world = _position([card], (11, 10), first=1)
    world.market[0] = None
    player = world.players[0]
    player.reserves.append(ReservedCard(card, True))
    player.tokens[:] = [0, 4, 4, 2, 0, 0]
    world.bank[:] = [stock - held for stock, held in zip(world.bank, player.tokens)]

    class AvoidTheWinningGem:
        def decide(self, obs, mask):
            action = Action.DISCARD if mask[Action.DISCARD] else next(mask.actions())
            horizon = (0.99,) * 5 if obs.turn == 0 and obs.phase is Phase.MAIN_ACTION else (0.0,) * 5
            return NeuralDecision(action, tuple(float(i == action) for i in range(ACTION_COUNT)),
                                  0.0, 0.0, (horizon, (0.0,) * 5), 0.0)

    hybrid = HybridAgent(AvoidTheWinningGem(), mode="endgame", gate=GateConfig(threat_score=20))
    first = hybrid.decide(world.get_observation(0), world.legal_mask())
    assert first.endgame == "forced_two_turns" and first.value == 1.0
    world.step(first.action)
    assert world.phase is Phase.DISCARD_GEMS and world.legal_mask()[Action.DISCARD]
    while world.phase is Phase.DISCARD_GEMS:
        world.step(hybrid.select_action(world.get_observation(0), world.legal_mask()))
    assert player.tokens[0] > 0

    world.step(next(world.legal_mask().actions()))
    purchase = hybrid.decide(world.get_observation(0), world.legal_mask())
    assert purchase.action == Action.BUY_RESERVED and purchase.endgame == "forced_win"
    world.step(purchase.action)
    assert world.winners == (0,)


def test_hybrid_is_unchanged_by_real_hidden_assignments(catalog):
    world = WorldState.new(catalog, seed=5)
    world.step(Action.RESERVE_DECK)
    alternative = world.clone()
    alternative.decks[0].reverse()
    own = alternative.players[0].reserves[0]
    alternative.players[0].reserves[0] = replace(own, card=alternative.decks[0][0])
    alternative.decks[0][0] = own.card
    world.players[0].score = alternative.players[0].score = 10
    actor = world.active_player
    assert world.get_observation(actor) == alternative.get_observation(actor)
    config = SearchConfig(simulations=16, depth=2)
    neural = _agent()
    original = HybridAgent(neural, seed=17, search=config, mode="gated")
    other = HybridAgent(neural, seed=17, search=config, mode="gated")
    left = original.decide(world.get_observation(actor), world.legal_mask())
    right = other.decide(alternative.get_observation(actor), alternative.legal_mask())
    assert left == right and left.searched
    assert original.telemetry["endgame"] == 1


@pytest.mark.parametrize("simulations", [16, 32])
def test_search_uses_exact_budget_and_legal_distribution(catalog, simulations, monkeypatch):
    world = WorldState.new(catalog, seed=12)
    mask, obs = world.legal_mask(), world.get_observation(0)
    neural = _agent()
    orders = set()
    batch_sizes = []
    original = WorldState.sample
    predict = neural.predict_observations

    def sample(observation, rng):
        sampled = original(observation, rng)
        orders.add(tuple(card.id for card in sampled.decks[0]))
        return sampled

    def count_leaves(leaves):
        batch_sizes.append(len(leaves))
        return predict(leaves)

    monkeypatch.setattr(WorldState, "sample", sample)
    monkeypatch.setattr(neural, "predict_observations", count_leaves)
    result = gumbel_search(obs, mask, neural.decide(obs, mask), neural, Random(41), SearchConfig(simulations))
    assert mask[result.action] and sum(result.visits) == simulations and len(orders) > 1
    assert max(batch_sizes) > 1
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert all(result.probabilities[i] == result.visits[i] == 0 for i in range(ACTION_COUNT) if not mask[i])


@pytest.mark.parametrize(("budget", "width"), [(16, 6), (128, 12)])
def test_auto_candidate_cap_respects_explicit_width_and_budget(catalog, budget, width):
    world = WorldState.new(catalog, seed=12)
    mask, obs = world.legal_mask(), world.get_observation(0)
    neural = _agent()
    policy = neural.decide(obs, mask)
    assert mask.bits.bit_count() > width
    for explicit in (None, 3):
        config = SearchConfig(budget, depth=1, auto_candidates=True, candidates=explicit)
        result = gumbel_search(obs, mask, policy, neural, Random(41), config)
        assert sum(v > 0 for v in result.visits) == (width if explicit is None else explicit)
        assert sum(result.visits) == budget and mask[result.action]


def test_world_pool_restarts_from_unmodified_worlds_for_each_root(catalog, monkeypatch):
    world = WorldState.new(catalog, seed=12)
    obs = world.get_observation(0)
    mask = LegalMask(1 << Action.RESERVE_MARKET)
    neural = _agent()
    policy = neural.decide(obs, mask)
    original = WorldState.sample
    snapshots = []

    def sample(observation, rng):
        sampled = original(observation, rng)
        snapshots.append((sampled, sampled.clone()))
        return sampled

    monkeypatch.setattr(WorldState, "sample", sample)
    config = SearchConfig(16, depth=3, determinization_pool=2)
    first = gumbel_search(obs, mask, policy, neural, Random(41), config)
    second = gumbel_search(obs, mask, policy, neural, Random(41), config)
    assert len(snapshots) == 2 * config.determinization_pool
    assert all(world == snapshot for world, snapshot in snapshots)
    assert first == second and first.max_depth > 1
    assert first.visits[Action.RESERVE_MARKET] == config.simulations


def test_batch_predictions_match_single_rows_and_gate_can_skip(catalog):
    worlds = [WorldState.new(catalog, seed=seed) for seed in (3, 4, 5)]
    leaves = [(world.get_observation(0), world.legal_mask()) for world in worlds]
    neural = _agent()
    batch = neural.predict_observations(leaves)
    for index, (obs, mask) in enumerate(leaves):
        single = neural.predict(*neural.encode(obs, mask))
        for left, right in zip(batch, single):
            torch.testing.assert_close(left[index:index + 1], right, atol=2e-6, rtol=2e-6)
    obs, mask = leaves[0]
    action = next(mask.actions())
    confident = NeuralDecision(action, tuple(float(i == action) for i in range(ACTION_COUNT)), 0, 0,
                               ((0,) * 5,) * 2, 0)
    assert trigger_reasons(obs, mask, confident, GateConfig()) == ()
    pressured = replace(confident, horizon_probabilities=((0,) * 5, (0.9,) * 5))
    assert trigger_reasons(obs, mask, pressured, GateConfig()) == ("opponent_threat",)


def _root_policy(actions, weights, value=0.0):
    priors = dict(zip(actions, weights))
    return NeuralDecision(actions[0], tuple(priors.get(a, 0.0) for a in range(ACTION_COUNT)),
                          0.0, value, ((0.0,) * 5,) * 2, 0.0)


def test_tree_expands_different_opponent_replies_and_backs_up_actor_values(monkeypatch):
    game = WorldState.new(Catalog((_card(1, 1),), ()), rules=Rules(target_points=1), seed=0)
    root_action = next(game.legal_mask().actions())
    root_mask = LegalMask(1 << root_action)
    opponent_edges = None
    batches = []
    finish = mcts._Root.result

    def capture(root):
        nonlocal opponent_edges
        first_reply = next(iter(root.history.branches.values()))
        opponent_edges = next(iter(first_reply.nodes.values())).edges
        return finish(root)

    class ReplyPolicy:
        def predict_observations(self, leaves):
            batches.append(len(leaves))
            logits = torch.full((len(leaves), ACTION_COUNT), -torch.inf)
            values = torch.empty(len(leaves))
            for i, (obs, mask) in enumerate(leaves):
                logits[i, next(mask.actions())] = 0.0
                if obs.active_player == 1:
                    logits[i, Action.BUY_MARKET] = 0.0
                values[i] = 0.5
            return Prediction(logits, values, torch.empty(0), torch.empty(0))

    monkeypatch.setattr(mcts._Root, "result", capture)
    result = gumbel_search(game.get_observation(0), root_mask, _root_policy([root_action], [1.0]),
                           ReplyPolicy(), Random(9), SearchConfig(simulations=16, depth=2))
    buy = opponent_edges[Action.BUY_MARKET]
    take = opponent_edges[min(opponent_edges)]
    assert buy.visits > 0 and take.visits > 0
    assert buy.q(0) == 1.0 and take.q(0) == -0.5
    initial_leaf_visits = result.visits[root_action] - buy.visits - take.visits
    assert result.value == pytest.approx((-0.5 * initial_leaf_visits - buy.visits + 0.5 * take.visits) / 16)
    assert len(batches) >= 2
    repeated = gumbel_search(game.get_observation(0), root_mask, _root_policy([root_action], [1.0]),
                             ReplyPolicy(), Random(17), SearchConfig(simulations=16, depth=2))
    assert result == repeated


def test_value_backup_follows_the_actor_across_microsteps():
    take, discard, reply = (mcts._Edge(pending=1) for _ in range(3))
    mcts._Path([(0, take), (0, discard), (1, reply)], actor=0, leaf=None, terminal=1.0).backup()
    assert [edge.q(0.0) for edge in (take, discard, reply)] == [1.0, 1.0, -1.0]
    assert all(edge.visits == 1 and edge.pending == 0 for edge in (take, discard, reply))


def test_information_set_shares_stats_after_an_unseen_card_changes(monkeypatch):
    cheap, expensive = _card(1, 0), _card(2, 0, (4,) * 5)
    game = WorldState.new(Catalog((cheap, expensive), ()), seed=0)
    game.market[:] = [None] * len(game.market)
    game.players[1].reserves.append(ReservedCard(cheap, True))
    game.players[1].tokens[-1] = 1
    game.bank[-1] -= 1
    game.decks[0] = [expensive]
    alternative = game.clone()
    alternative.players[1].reserves[0] = ReservedCard(expensive, True)
    alternative.decks[0] = [cheap]
    obs = game.get_observation(0)
    assert alternative.get_observation(0) == obs

    root_action = Action.TAKE_DOUBLE
    opponent_reply = Action.TAKE_DOUBLE + 1
    continuation = Action.TAKE_DOUBLE + 2
    after_reply = []
    for world in (game, alternative):
        position = world.clone()
        position.step(root_action)
        position.step(opponent_reply)
        after_reply.append(position.get_observation(0))
    assert after_reply[0] == after_reply[1]

    paths = []
    samples = iter((game, alternative) * 3)
    simulate = mcts._Root.simulate

    def sample(_obs, _rng):
        return next(samples).clone()

    def trace(root, action, frontier):
        path = simulate(root, action, frontier)
        paths.append(path)
        return path

    class FixedReplies:
        def predict_observations(self, leaves):
            logits = torch.full((len(leaves), ACTION_COUNT), -torch.inf)
            for row, (observation, mask) in enumerate(leaves):
                preferred = continuation if observation.viewer == 0 else opponent_reply
                logits[row, preferred if mask[preferred] else next(mask.actions())] = 0
            return Prediction(logits, torch.full((len(leaves),), 0.5), torch.empty(0), torch.empty(0))

    monkeypatch.setattr(WorldState, "sample", sample)
    monkeypatch.setattr(mcts._Root, "simulate", trace)
    result = gumbel_search(obs, LegalMask(1 << root_action), _root_policy([root_action], [1.0]),
                           FixedReplies(), Random(7), SearchConfig(simulations=6, c_scale=0))

    cheap_node, expensive_node = paths[0].leaf, paths[1].leaf
    assert cheap_node is not expensive_node
    assert Action.BUY_RESERVED in cheap_node.edges and Action.BUY_RESERVED not in expensive_node.edges
    assert paths[2].edges[1][1] is cheap_node.edges[opponent_reply]
    assert paths[3].edges[1][1] is expensive_node.edges[opponent_reply]
    shared_continuation = paths[2].leaf.edges[continuation]
    assert all(len(path.edges) > 2 and path.edges[2][0] == 0 and path.edges[2][1] is shared_continuation
               for path in paths[3:])
    assert shared_continuation.visits == 3 and shared_continuation.pending == 0
    assert shared_continuation.q(0) == pytest.approx(-1 / 6)
    assert result.visits[root_action] == 6


def test_zero_noise_uses_pure_prior_and_minmax_handles_equal_q(monkeypatch):
    game = WorldState.new(Catalog((_card(1, 1),), ()), seed=3)
    actions = list(game.legal_mask().actions())[:3]
    mask = LegalMask(sum(1 << action for action in actions))
    policy = _root_policy(actions, [0.6, 0.3, 0.1], value=0.25)

    class NoNoise(Random):
        def random(self):
            pytest.fail("zero Gumbel scale must not draw a random perturbation")

    def equal_values(root, action, frontier):
        edge = root.edges[action]
        edge.pending += 1
        return mcts._Path([(0, edge)], 0, None, 0.25)

    monkeypatch.setattr(mcts._Root, "simulate", equal_values)
    config = SearchConfig(simulations=16, candidates=2, q_norm="minmax")
    first = gumbel_search(game.get_observation(0), mask, policy, None, NoNoise(1), config)
    second = gumbel_search(game.get_observation(0), mask, policy, None, NoNoise(8), config)
    assert first == second and first.action == actions[0]
    assert first.visits[actions[2]] == 0
    assert all(isfinite(probability) for probability in first.probabilities)
    assert [first.probabilities[a] for a in actions] == pytest.approx([0.6, 0.3, 0.1])


def test_final_halving_compares_equal_visits_before_spending_leftover_budget(monkeypatch):
    game = WorldState.new(Catalog((_card(1, 1),), ()), seed=4)
    heavy, light = list(game.legal_mask().actions())[:2]
    mask = LegalMask((1 << heavy) | (1 << light))

    def score_paths(root, action, frontier):
        edge = root.edges[action]
        edge.pending += 1
        return mcts._Path([(0, edge)], 0, None, -1 if action == heavy else 1)

    monkeypatch.setattr(mcts._Root, "simulate", score_paths)
    result = gumbel_search(game.get_observation(0), mask, _root_policy([heavy, light], [0.55, 0.45]),
                           None, Random(42), SearchConfig(simulations=17))
    assert result.visits[heavy] == 8 and result.visits[light] == 9
    assert result.action == light
    assert result.probabilities[light] > result.probabilities[heavy]


@pytest.mark.parametrize("invalid", [
    {"value_weight": float("inf")}, {"gumbel_scale": -1}, {"q_norm": "zscore"}, {"determinization_pool": -1},
])
def test_invalid_search_configuration_is_rejected(invalid):
    with pytest.raises(ValueError):
        SearchConfig(**invalid)


def test_completed_q_weights_the_visited_prior_and_blends_the_root():
    edges = {0: mcts._Edge(prior=0.6, visits=1, total=1),
             1: mcts._Edge(prior=0.2, visits=3, total=-3),
             2: mcts._Edge(prior=0.2)}
    assert mcts._completed_q(edges, -0.5) == pytest.approx({0: 1, 1: -1, 2: 0.3})
    config = SearchConfig(c_visit=1, c_scale=0.5)
    assert mcts._scaled_q(edges, -0.5, config) == pytest.approx({0: 2, 1: -2, 2: 0.6})


@pytest.mark.parametrize("simulations", [16, 32, 128, 256, 512, 1024])
def test_full_root_coverage_finds_low_prior_win(catalog, simulations, monkeypatch):
    game = WorldState.new(catalog, seed=4)
    actions = list(game.legal_mask().actions())
    choice = actions[-1]
    policy = _root_policy(actions, [1 / (len(actions) - 1)] * (len(actions) - 1) + [1e-10])

    def score_path(root, action, frontier):
        edge = root.edges[action]
        edge.pending += 1
        return mcts._Path([(0, edge)], 0, None, 1 if action == choice else -1)

    monkeypatch.setattr(mcts._Root, "simulate", score_path)
    result = gumbel_search(game.get_observation(0), game.legal_mask(), policy, None, Random(2),
                           SearchConfig(simulations=simulations))
    assert sum(result.visits) == simulations
    if simulations >= 128:
        assert result.action == choice and all(result.visits[a] > 0 for a in actions)
    else:
        assert result.visits[choice] == 0


def test_full_turn_cap_includes_same_actor_microsteps_and_default_extends_deeper():
    game = WorldState.new(Catalog((_card(1, 1),), ()), seed=0)
    game.players[0].tokens[:] = [2, 2, 2, 2, 2, 0]
    game.bank[:5] = [2] * 5
    first = next(game.legal_mask().actions())
    mask = LegalMask(1 << first)
    obs = game.get_observation(0)
    neural = _agent()
    policy = _root_policy([first], [1.0])
    cap = gumbel_search(obs, mask, policy, neural, Random(9), SearchConfig(128, turn_depth=1))
    legacy = gumbel_search(obs, mask, policy, neural, Random(9), SearchConfig(128, depth=3))
    unlimited = gumbel_search(obs, mask, policy, neural, Random(9), SearchConfig(128))
    assert cap.max_depth == 4
    assert legacy.max_depth == 3
    assert unlimited.max_depth > cap.max_depth


def test_cross_game_search_batches_match_serial_search(catalog, monkeypatch):
    worlds = [WorldState.new(catalog, seed=seed) for seed in (3, 4, 5)]
    neural = _agent()
    requests = []
    for seed, world in enumerate(worlds):
        obs, mask = world.get_observation(0), world.legal_mask()
        requests.append(mcts.SearchRequest(obs, mask, neural.decide(obs, mask), Random(seed),
                                           SearchConfig(simulations=16 + seed, gumbel_scale=1)))
    frontiers = []
    predict = neural.predict_observations

    def measure(rows):
        frontiers.append(len(rows))
        return predict(rows)

    monkeypatch.setattr(neural, "predict_observations", measure)
    jointly = mcts.gumbel_search_batch(requests, neural)
    joint_batch = max(frontiers)
    frontiers.clear()
    for request, actual, seed in zip(requests, jointly, range(3), strict=True):
        expected = gumbel_search(request.observation, request.mask, request.policy, neural, Random(seed), request.config)
        assert actual.action == expected.action
        assert actual.visits == expected.visits and actual.max_depth == expected.max_depth
        assert actual.probabilities == pytest.approx(expected.probabilities, abs=1e-5)
    assert joint_batch > max(frontiers)
