from random import Random

import pytest

from engine import Action, Card, Catalog, Noble, Phase, Rules, WorldState
from engine.actions import MARKET_SLOTS
from engine.state import ReservedCard
from features.plans import PlanConfig, plan_position

CONFIG = PlanConfig(3, 6)


def _card(slot, points, color, cost=(0, 0, 0, 0, 0)):
    return Card(slot, 1, points, color, cost)


def _world(cards, nobles=(), target=15, deck=()):
    world = WorldState.new(Catalog(tuple(card for card in cards if card is not None) + tuple(deck), tuple(nobles)),
                           seed=3, rules=Rules(target_points=target))
    world.market[:] = [*cards] + [None] * (MARKET_SLOTS - len(cards))
    world.decks[:] = [list(deck), [], []]
    return world


def _plans(world):
    observation, mask = world.get_observation(world.active_player), world.legal_mask()
    actor, opponent = plan_position(observation, mask, CONFIG)
    assert all(mask[plan.route.first] for plan in actor.candidates)
    return actor, opponent


def test_discount_chain_earns_noble_and_preserves_time_score_frontier():
    white = _card(0, 0, 0)
    blue = _card(1, 1, 1, (1, 0, 0, 0, 0))
    green = _card(2, 2, 2, (1, 1, 0, 0, 0))
    red = _card(3, 1, 3)
    noble = Noble(10, 3, (1, 1, 1, 0, 0))
    world = _world([white, blue, green, red], [noble], target=6)
    player = world.players[0]
    player.tokens[4] = 2
    world.bank[4] -= 2
    plans, _ = _plans(world)
    race = plans.candidates[0].route
    assert (race.cards, race.first, race.turns, race.hit, race.points) == ((0, 1, 2), Action.BUY_MARKET, 3, 3, 6)
    assert race.savings == 3 and race.nobles == 0
    assert race.tokens == (0, 0, 0, 0, 2, 0)
    assert race.bank == tuple(world.bank)
    assert {(r.turns, r.points) for r in plans.frontier} >= {(1, 1), (3, 6)}

    for slot in race.cards:
        world.step(Action.BUY_MARKET + slot)
        assert world.active_player == 1
        world.active_player = 0  # The planner holds the opponent still.
    assert player.score == race.points and tuple(player.bonuses) == race.bonuses
    assert tuple(player.tokens) == race.tokens and tuple(world.bank) == race.bank


def test_gold_reservation_and_payment_preserve_bank_and_shift_reserve_actions():
    reserved = _card(14, 3, 1, (1, 0, 0, 0, 0))
    blind = _card(18, 0, 2)
    world = _world([None], target=3, deck=[reserved, blind])
    world.decks[0].remove(reserved)
    world.players[0].reserves.append(ReservedCard(reserved, True))
    world.bank[0] = 0
    world.players[1].tokens[0] = 4
    race = _plans(world)[0].candidates[0].route
    assert (race.first, race.turns, race.hit, race.cards) == (Action.RESERVE_DECK, 2, 2, (MARKET_SLOTS,))
    assert race.reserves == (-1,) and race.deck_uses == (1, 0, 0)
    assert race.demand[-1] == 1 and race.bank[-1] == world.bank[-1]
    world.step(race.first)
    world.active_player = 0
    assert world.legal_mask()[Action.BUY_RESERVED]
    world.step(Action.BUY_RESERVED)
    assert world.players[0].score == 3 and tuple(world.bank) == race.bank


def test_take_and_overflow_make_progress_without_inventing_stock():
    payoff = _card(0, 4, 1, (2, 0, 0, 0, 0))
    world = _world([payoff], target=4)
    world.players[0].tokens[:] = [0, 4, 4, 2, 0, 0]
    world.bank[:] = [4, 0, 0, 2, 4, 5]
    race = _plans(world)[0].candidates[0].route
    assert race.first == Action.TAKE_DOUBLE and race.hit == 2
    assert race.demand[0] == 2 and race.tokens[0] == 0
    assert sum(race.tokens) <= 10
    assert tuple(a + b for a, b in zip(race.tokens, race.bank)) == (4, 4, 4, 4, 4, 5)

    world.step(race.first)
    discards, _ = _plans(world)
    assert discards.candidates[0].route.first in (Action.DISCARD + 1, Action.DISCARD + 2, Action.DISCARD + 3)
    assert discards.candidates[0].route.hit == 2


def test_replans_after_opponent_reserves_fast_finish():
    fast = _card(0, 4, 0)
    fallback = _card(1, 4, 1, (2, 0, 0, 0, 0))
    world = _world([fast, fallback], target=4)
    actor, opponent = _plans(world)
    primary = actor.candidates[0]
    assert primary.route.first == Action.BUY_MARKET and primary.route.hit == 1
    assert opponent.candidates[0].route.cards == (0,) and primary.conflict > 0
    assert primary.key_card == 0 and primary.removal_turns == 1
    assert primary.alternative.cards == (1,)
    world.active_player = 1
    world.step(Action.RESERVE_MARKET)
    alternative = _plans(world)[0].candidates[0].route
    assert alternative.cards == (1,) and alternative.first == Action.TAKE_DOUBLE and alternative.hit == 2


@pytest.mark.parametrize("with_refill", [False, True])
def test_pending_market_purchase_is_excluded_from_all_opponent_routes(with_refill):
    committed = _card(0, 4, 0, (1, 0, 0, 0, 0))
    fallback = _card(1, 4, 1, (0, 2, 0, 0, 0))
    filler = _card(2, 0, 2)
    refill = [_card(3, 4, 3)] if with_refill else []
    world = _world([committed, fallback, filler], target=4, deck=refill)
    world.players[0].tokens[0] = world.players[1].tokens[0] = 1
    world.players[0].tokens[-1] = 1
    world.bank[0] -= 2
    world.bank[-1] -= 1
    assert _plans(world)[1].candidates[0].route.hit == 1

    world.step(Action.BUY_MARKET)
    assert world.phase is Phase.CHOOSE_PAYMENT and world.market[0] == committed
    actor, opponent = _plans(world)
    assert actor.candidates[0].route.cards == (0,)
    assert {option.route.first for option in actor.candidates} == set(world.legal_mask().actions())
    assert opponent.candidates[0].route.cards == (1,) and opponent.candidates[0].route.hit == 2
    assert opponent.candidates[0].alternative is not None
    opponent_routes = (*opponent.frontier, *(plan.route for plan in opponent.candidates),
                       *(plan.alternative for plan in opponent.candidates if plan.alternative is not None))
    assert all(0 not in route.cards and 0 not in route.dependencies for route in opponent_routes)
    assert all(route.deck_uses == (int(with_refill), 0, 0) for route in opponent_routes)


@pytest.mark.parametrize("can_match_score", [False, True])
def test_partial_removal_cost_requires_the_original_point_gain(can_match_score):
    best = _card(0, 4, 0)
    cards = [best, _card(1, 0, 1)]
    if can_match_score:
        cards.extend([_card(2, 4, 2, (0, 2, 0, 0, 0)),
                      _card(3, 10, 3, (0, 0, 0, 0, 4))])
    world = _world(cards, target=20)
    actor, _ = _plans(world)
    original = next(plan for plan in actor.candidates if plan.route.cards == (0,))
    assert original.route.hit is None and original.route.turns == 1
    assert original.key_card == 0 and original.alternative is not None
    if can_match_score:
        assert original.removal_turns == 1
        assert (original.alternative.cards, original.alternative.points, original.alternative.turns) == ((2,), 4, 2)
    else:
        assert original.removal_turns is None
        assert (original.alternative.cards, original.alternative.points, original.alternative.turns) == ((1,), 0, 1)


def test_hidden_opponent_reserves_and_replacement_decks_do_not_change_observed_plans():
    shown = _card(0, 4, 0)
    unseen_a, unseen_b = _card(1, 0, 1), _card(2, 8, 2)
    world = _world([shown], deck=[unseen_a, unseen_b])
    world.decks[0].pop(0)
    world.players[1].reserves.append(ReservedCard(unseen_a, True))
    second = world.clone()
    second.players[1].reserves[0] = ReservedCard(unseen_b, True)
    second.decks[0][:] = [unseen_a]
    assert world.get_observation(0) == second.get_observation(0)
    assert _plans(world) == _plans(second)


def test_hot_start_and_ordered_plan_values():
    torch = pytest.importorskip("torch")
    from agents.neural import NeuralAgent
    from nn.checkpoints import with_plans
    from nn.encoding import TOKEN_COUNT
    from nn.models import ModelConfig, build_model
    from nn.plan_encoding import PLAN_CARDS

    world = _world([_card(0, 0, 0), _card(1, 1, 1, (1, 0, 0, 0, 0))], target=1)
    obs, mask = world.get_observation(0), world.legal_mask()
    base = build_model(ModelConfig(use_domain_physics=False, d_model=16, n_layers=1))
    baseline = NeuralAgent(base).predict_observations([(obs, mask)])
    for mode in ("features", "attention"):
        actor = NeuralAgent(with_plans(base, mode, 3, 6))
        tokens, legal = actor.encode(obs, mask)
        prediction, values = actor.model.forward_with_plans(tokens[None], legal[None])
        for expected, actual in zip(baseline, prediction, strict=True):
            torch.testing.assert_close(expected, actual)
        assert torch.isfinite(values).all()
        assert prediction.logits[0, ~legal].isneginf().all()
    order = tokens[TOKEN_COUNT:, PLAN_CARDS]
    row = (order.bool().sum(dim=-1) == 2).nonzero()[0].item()
    assert order[row, :2].tolist() == [1, 2]
    swapped = tokens.clone()
    swapped[TOKEN_COUNT + row, PLAN_CARDS.start:PLAN_CARDS.start + 2] = torch.tensor([2, 1])
    _, changed = actor.model.forward_with_plans(swapped[None], legal[None])
    assert not torch.isclose(changed[0, row], values[0, row])


def test_guidance_modifies_root_and_leaf_priors_without_pruning(monkeypatch):
    pytest.importorskip("torch")
    from agents.neural import NeuralAgent
    from nn.models import ModelConfig, build_model
    from search import gumbel as search

    world = _world([_card(0, 4, 0), _card(1, 3, 1)])
    agent = NeuralAgent(build_model(ModelConfig(use_domain_physics=False, d_model=16, n_layers=1)))
    obs, mask = world.get_observation(0), world.legal_mask()
    decision = agent.decide(obs, mask)
    observed = []
    original = search._guided_priors

    def record(logits, observation, legal, weight, config):
        prior = original(logits, observation, legal, weight, config)
        if weight:
            observed.append(observation)
            assert set(prior) == set(legal.actions()) and min(prior.values()) > 0
        return prior

    monkeypatch.setattr(search, "_guided_priors", record)
    config = search.SearchConfig(simulations=6, plan_prior_weight=0.75)
    result = search.gumbel_search(obs, mask, decision, agent, Random(44), config)
    assert sum(result.visits) == config.simulations and mask[result.action]
    assert observed[0] == obs and any(leaf.viewer == 1 for leaf in observed[1:])
    assert all(leaf.viewer == leaf.active_player for leaf in observed)
