import json
from collections import Counter
from random import Random

import pytest

from agents import RandomAgent
from engine import ACTION_COUNT, Action, Card, Catalog, Noble, Phase, Rules, WorldState
from engine.actions import TAKE_SETS
from engine.catalog import GOLD


def _card(id=1, *, points=1, bonus=0, cost=(0, 0, 0, 0, 0)):
    return Card(id, 1, points, bonus, cost)


def _game(card, nobles=()):
    return WorldState.new(Catalog((card,), nobles), seed=17)


def _hand(world, player, tokens):
    for color, count in enumerate(tokens):
        world.players[player].tokens[color] += count
        world.bank[color] -= count


def _cards_in_world(world):
    return [card.id for card in world.market if card is not None] + [
        card.id for deck in world.decks for card in deck
    ] + [card.id for player in world.players for card in player.purchased] + [
        reserve.card.id for player in world.players for reserve in player.reserves
    ]


def test_external_json_and_standard_cardinality(tmp_path, catalog):
    assert Counter(card.level for card in catalog.cards) == {1: 15, 2: 10, 3: 10}
    assert len(catalog.nobles) == 5
    with pytest.raises(ValueError, match="40/30/20"):
        catalog.validate_standard_counts()

    cards = [
        {"id": 100 * level + i, "level": level, "color": "green", "points": 1, "cost": {"white": 2}}
        for level, count in ((1, 40), (2, 30), (3, 20)) for i in range(count)
    ]
    nobles = [{"id": i, "points": 3, "requirements": {"blue": 2}} for i in range(10)]
    cards_path, nobles_path = tmp_path / "cards.json", tmp_path / "nobles.json"
    cards_path.write_text(json.dumps(cards), encoding="utf-8")
    nobles_path.write_text(json.dumps(nobles), encoding="utf-8")
    generated = Catalog.load(cards_path, nobles_path)
    generated.validate_standard_counts()
    assert generated.cards[0].cost == (2, 0, 0, 0, 0)
    assert generated.nobles[0].requirements == (0, 2, 0, 0, 0)

    cards_path.write_text(json.dumps([cards[0], cards[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate IDs"):
        Catalog.load(cards_path, nobles_path)
    cards[0]["cost"]["gold"] = 1
    cards_path.write_text(json.dumps(cards), encoding="utf-8")
    with pytest.raises(ValueError, match="recognized colors"):
        Catalog.load(cards_path, nobles_path)


def test_gold_payment_and_optional_substitution():
    world = _game(_card(points=2, cost=(2, 0, 1, 0, 0)))
    _hand(world, 0, (1, 0, 1, 0, 0, 2))
    assert world.legal_mask()[Action.BUY_MARKET]
    world.step(Action.BUY_MARKET)
    assert world.phase is Phase.CHOOSE_PAYMENT
    assert world.payment.tokens == (1, 0, 1, 0, 0, 1)
    world.step(Action.USE_GOLD + 2)
    assert tuple(world.legal_mask().actions()) == (Action.CONFIRM_PAYMENT,)
    world.step(Action.CONFIRM_PAYMENT)
    assert world.players[0].tokens == [0, 0, 1, 0, 0, 0]
    assert world.players[0].score == 2
    assert world.bank[GOLD] == 5
    assert world.market[0] is None
    assert world.active_player == 1


def test_take_stock_threshold_and_discard_uses_same_turn():
    world = _game(_card(cost=(3, 3, 3, 3, 3)))
    _hand(world, 0, (1, 1, 1, 1, 1, 5))
    assert len(world.legal_mask()) == ACTION_COUNT
    assert len(tuple(world.legal_mask())) == ACTION_COUNT
    assert not world.legal_mask()[Action.TAKE_DOUBLE]
    before = world.clone()
    with pytest.raises(ValueError, match="illegal action"):
        world.step(Action.TAKE_DOUBLE)
    assert world == before
    world.step(TAKE_SETS.index((0, 1, 2)))
    assert world.phase is Phase.DISCARD_GEMS and world.turn == 0
    for color in (GOLD, 1, 0):
        world.step(Action.DISCARD + color)
    assert sum(world.players[0].tokens) == 10
    assert world.phase is Phase.MAIN_ACTION and world.turn == 1


def test_short_bank_requires_taking_all_available_distinct_colors():
    world = _game(_card())
    _hand(world, 1, (4, 4, 4, 0, 0, 0))
    mask = world.legal_mask()
    assert mask[TAKE_SETS.index((3, 4))]
    assert not mask[TAKE_SETS.index((3,))]


def test_hidden_reservation_clone_and_conditional_sampling(catalog):
    world = WorldState.new(catalog, seed=9)
    world.step(Action.RESERVE_DECK)
    world.step(Action.RESERVE_MARKET + 4)
    own = world.get_observation(0)
    opposing = world.get_observation(1)
    assert own.players[0].reserves[0].card is not None
    assert opposing.players[0].reserves[0].card is None
    assert opposing.players[0].reserves[0].level == 1
    assert own.players[1].reserves[0].card == world.players[1].reserves[0].card

    clone = world.clone()
    clone.step(next(clone.legal_mask().actions()))
    assert world.get_observation(1) == opposing
    assert world.decks == clone.decks
    rng = Random(91)
    sampled_cards = set()
    for _ in range(40):
        sample = WorldState.sample(opposing, rng)
        assert sample.get_observation(1) == opposing
        assert sorted(_cards_in_world(sample)) == sorted(card.id for card in catalog.cards)
        sampled_cards.add(sample.players[0].reserves[0].card.id)
    assert len(sampled_cards) > 1


def test_reservation_with_empty_gold_and_limit(catalog):
    world = WorldState.new(catalog, seed=5)
    _hand(world, 1, (0, 0, 0, 0, 0, 5))
    for _ in range(3):
        world.step(Action.RESERVE_DECK)
        assert world.players[0].tokens[GOLD] == 0
        while world.active_player == 1:
            world.step(next(world.legal_mask().actions()))
    assert not world.legal_mask()[Action.RESERVE_DECK]
    assert not any(Action.RESERVE_MARKET <= action < Action.PASS for action in world.legal_mask().actions())


def test_two_nobles_require_choice_then_only_one_is_awarded():
    nobles = (Noble(31, 3, (1, 0, 0, 0, 0)), Noble(32, 3, (1, 0, 0, 0, 0)))
    world = _game(_card(points=1), nobles)
    world.step(Action.BUY_MARKET)
    assert world.phase is Phase.CHOOSE_NOBLE and world.turn == 0
    assert tuple(world.legal_mask().actions()) == (Action.CHOOSE_NOBLE, Action.CHOOSE_NOBLE + 1)
    chosen = world.nobles[1]
    world.step(Action.CHOOSE_NOBLE + 1)
    assert world.players[0].nobles == [chosen]
    assert world.players[0].score == 4
    assert world.nobles[0] is not None


@pytest.mark.parametrize(("purchases", "winner"), [(1, (0,)), (2, ()), (3, (1,))])
def test_final_round_and_tie_break(purchases, winner):
    cards = (_card(1, points=15), _card(2, points=15))
    world = WorldState.new(Catalog(cards, ()), seed=4, first_player=1)
    world.players[1].purchased.append(_card(99))
    world.players[0].purchased.extend(_card(id) for id in range(100, 100 + purchases - 1))
    world.step(Action.BUY_MARKET)
    assert world.active_player == 0 and world.winners is None
    world.step(Action.BUY_MARKET + 1)
    assert world.turn == 2
    assert world.winners == winner
    assert world.phase is Phase.TERMINAL
    assert not tuple(world.legal_mask().actions())


@pytest.mark.parametrize(("players", "tokens"), [(2, 4), (3, 5), (4, 7)])
def test_player_count_setup(catalog, players, tokens):
    world = WorldState.new(catalog, seed=20, rules=Rules(players))
    assert len(world.players) == players
    assert len(world.nobles) == players + 1
    assert world.bank == [tokens] * GOLD + [5]


def test_random_fuzz_2000_complete_games(catalog):
    expected_cards = sorted(card.id for card in catalog.cards)
    for seed in range(2000):
        world = WorldState.new(catalog, seed=seed)
        players = (RandomAgent(seed + 2000), RandomAgent(seed + 4000))
        for _ in range(2048):
            actor = world.active_player
            action = players[actor].select_action(world.get_observation(actor), world.legal_mask())
            world.step(action)
            assert all(
                bank >= 0 and bank + sum(player.tokens[color] for player in world.players) == supply
                for color, (bank, supply) in enumerate(zip(world.bank, world.rules.initial_bank))
            ), (seed, world.turn, action)
            assert sorted(_cards_in_world(world)) == expected_cards, (seed, world.turn, action)
            assert all(len(player.reserves) <= 3 for player in world.players)
            if world.winners is not None:
                assert max(player.score for player in world.players) >= world.rules.target_points
                assert world.turn % 2 == 0
                break
        else:
            pytest.fail(f"random game did not finish for seed {seed}")
