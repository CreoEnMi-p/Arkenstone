from random import Random

from engine import Action, Card, Catalog, Rules, WorldState
from features.entities import extract_features, two_card_plans


def test_clock_and_counterfactual_choose_the_alternative_path():
    cards = (Card(1, 1, 5, 0, (0, 0, 0, 0, 0)), Card(2, 1, 2, 1, (0, 0, 0, 0, 0)))
    world = WorldState.new(Catalog(cards, ()), rules=Rules(target_points=5), seed=2)
    features = extract_features(world.get_observation(1))
    clock = features.players[1].clock
    assert clock.lower_bound == clock.projected_turns == 1
    assert clock.frontier == ((0, 0), (1, 5), (2, 7))
    assert features.relative_progress == (0, 0)
    by_id = {token.card.id: token for token in features.cards}
    assert by_id[1].turns == by_id[2].turns == (1, 1)
    assert by_id[1].block_turns == (2, 2)
    assert by_id[2].block_turns == (0, 0)


def test_two_card_plan_can_unlock_unreachable_purchase():
    first = Card(1, 1, 0, 0, (0, 0, 0, 0, 0))
    second = Card(2, 1, 5, 1, (2, 2, 2, 2, 3))
    world = WorldState.new(Catalog((first, second), ()), seed=2)
    obs = world.get_observation(0)
    features = extract_features(obs)
    token = next(token for token in features.cards if token.card == second)
    assert token.turns == (None, None)
    plans = two_card_plans(obs, 0, ((first, 1, True), (second, None, True)))
    assert any(plan.cards == (1, 2) and plan.points == 5 for plan in plans)
    assert features.players[0].clock.projected_turns is not None


def test_tokens_do_not_expose_the_identity_or_features_of_hidden_reservations(catalog):
    world = WorldState.new(catalog, seed=5)
    world.step(Action.RESERVE_DECK)
    obs = world.get_observation(1)
    features = extract_features(obs)
    reserve = next(token for token in features.cards if token.owner == 0)
    assert reserve.card is None and reserve.level == 1
    assert reserve.turns == (None, None)
    assert extract_features(WorldState.sample(obs, Random(7)).get_observation(1)) == features


def test_market_permutation_preserves_token_values(catalog):
    world = WorldState.new(catalog, seed=42)
    before = extract_features(world.get_observation(0))
    world.market[:4] = reversed(world.market[:4])
    after = extract_features(world.get_observation(0))
    assert before.players == after.players
    assert before.relative_progress == after.relative_progress
    assert {token.card.id: (token.turns, token.block_turns) for token in before.cards} == {
        token.card.id: (token.turns, token.block_turns) for token in after.cards
    }
