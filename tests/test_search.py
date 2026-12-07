from dataclasses import replace
from random import Random

import pytest

torch = pytest.importorskip("torch")

from agents.hybrid import HybridAgent
from agents.neural import NeuralAgent, NeuralDecision
from engine import ACTION_COUNT, Action, Card, Catalog, Noble, Phase, WorldState
from engine.actions import TAKE_SETS
from engine.state import ReservedCard
from nn.models import ModelConfig, build_model
from search.endgame import solve_endgame
from search.gate import GateConfig, trigger_reasons
from search.gumbel import SearchConfig, gumbel_search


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
    return solve_endgame(world.get_observation(world.active_player), world.legal_mask())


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
    world.step(tactic.action)
    assert not world.legal_mask()[Action.BUY_MARKET]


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
    original = WorldState.sample

    def sample(observation, rng):
        sampled = original(observation, rng)
        orders.add(tuple(card.id for card in sampled.decks[0]))
        return sampled

    monkeypatch.setattr(WorldState, "sample", sample)
    result = gumbel_search(obs, mask, neural.decide(obs, mask), neural, Random(41), SearchConfig(simulations))
    assert mask[result.action] and sum(result.visits) == simulations and len(orders) > 1
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert all(result.probabilities[i] == result.visits[i] == 0 for i in range(ACTION_COUNT) if not mask[i])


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
