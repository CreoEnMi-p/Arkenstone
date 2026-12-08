from dataclasses import replace
from os import environ
from pathlib import Path
from random import Random

import pytest

from engine import Action, Card, Catalog, Noble, Phase, Rules, WorldState
from engine.actions import TAKE_SETS
from engine.catalog import COLORS
from engine.state import ReservedCard
from eval import splendor_zero_adapter as bridge

np = pytest.importorskip("numpy")


def _catalog():
    levels = (1,) * 40 + (2,) * 30 + (3,) * 20
    cards = tuple(Card(2000 + 11*i, level, i % 4, i % 5, (i % 5, i // 5 % 4, i // 20, 0, 0))
                  for i, level in enumerate(levels))
    nobles = tuple(Noble(800 + 7*i, 3, (i, 0, 0, 0, 0)) for i in range(10))
    return Catalog(cards, nobles)


def _records(catalog):
    order = [COLORS.index(color) for color in bridge.V1_COLORS]
    cards = [(c.level, bridge.V1_COLORS.index(COLORS[c.color]), c.points, tuple(c.cost[i] for i in order))
             for c in reversed(catalog.cards)]
    nobles = [(n.points, tuple(n.requirements[i] for i in order)) for n in reversed(catalog.nobles)]
    return cards, nobles


def _world(catalog):
    world = WorldState.new(catalog, seed=3, rules=Rules(splendor_zero_v1=True))
    for i, level in enumerate(range(1, 4)):
        cards = [card for card in catalog.cards if card.level == level]
        world.market[4*i:4*i+4] = cards[:4]
        world.decks[i] = cards[4:]
    return world


def _wire(adapter, world, reserve_slots=None):
    obs = world.get_observation(world.active_player)
    row = bytearray(bridge.OBS_SIZE)
    row[:4] = bytes((2, obs.viewer, bridge.PHASES.index(obs.phase), any(p.score >= 15 for p in obs.players)))
    row[4:8] = obs.turn.to_bytes(4, "little")

    def colors(values):
        return bytes(values[i] for i in adapter.arena_colors[:len(values)])

    row[8:14] = colors(obs.bank)
    row[14:17] = bytes(obs.deck_sizes)
    row[17:22] = bytes(bridge.EMPTY if n is None else adapter.noble_ids[n.id]
                       for n in (*obs.nobles, *((None,) * (5 - len(obs.nobles)))))
    row[22:34] = bytes(bridge.EMPTY if c is None else adapter.card_ids[c.id] for c in obs.market)
    for seat, player in enumerate(obs.players):
        base = 34 + 115*seat
        row[base:base+6] = colors(player.tokens)
        row[base+6:base+11] = colors(player.bonuses)
        row[base+11:base+13] = bytes((player.score, len(player.purchased)))
        for card in player.purchased:
            row[base+13+adapter.card_ids[card.id]] = 1
        for slot in range(3):
            row[base+103+3*slot] = bridge.EMPTY
        slots = range(len(player.reserves)) if reserve_slots is None else reserve_slots[seat]
        for reserve, slot in zip(player.reserves, slots, strict=True):
            offset = base + 103 + 3*slot
            card_id = bridge.EMPTY if reserve.card is None else adapter.card_ids[reserve.card.id]
            row[offset:offset+3] = bytes((card_id, reserve.level, reserve.hidden))
        claims = sum(1 << adapter.noble_ids[noble.id] for noble in player.nobles)
        row[base+112:base+114] = claims.to_bytes(2, "little")
    return row


def _mask(*actions):
    return bytes(i in actions for i in range(bridge.ACTION_COUNT))


def test_full_signature_bijection_with_unrelated_ids_and_color_order(monkeypatch):
    monkeypatch.setattr(bridge, "V1_COLORS", ("black", "green", "red", "white", "blue"))
    catalog = _catalog()
    cards, nobles = _records(catalog)
    adapter = bridge.ArenaAdapter(catalog, cards, nobles, None)
    assert adapter.cards == tuple(reversed(catalog.cards))
    assert adapter.nobles == tuple(reversed(catalog.nobles))
    assert all(adapter.cards[adapter.card_ids[c.id]] == c for c in catalog.cards)
    assert all(adapter.nobles[adapter.noble_ids[n.id]] == n for n in catalog.nobles)
    with pytest.raises(ValueError, match="card catalogs"):
        bridge.ArenaAdapter(catalog, [cards[0], *cards[:-1]], nobles, None)
    with pytest.raises(ValueError, match="noble catalogs"):
        bridge.ArenaAdapter(catalog, cards, [nobles[0], *nobles[:-1]], None)
    duplicate_ids = Catalog((replace(catalog.cards[0], id=catalog.cards[1].id), *catalog.cards[1:]), catalog.nobles)
    with pytest.raises(ValueError, match="IDs must be unique"):
        bridge.ArenaAdapter(duplicate_ids, cards, nobles, None)


def test_main_translates_takes_market_and_holey_reserved_slots():
    world = _world(_catalog())
    actor = world.players[0]
    actor.reserves.append(ReservedCard(world.decks[0].pop(0), True))
    actor.tokens[0], actor.tokens[5] = 3, 1
    world.bank[0] -= 3
    world.bank[5] -= 1
    take = TAKE_SETS.index((0, 2, 4))

    def choose(obs, mask, rng):
        assert obs.players[0].reserves[0].card == actor.reserves[0].card
        assert set(mask.actions()) == {take, Action.BUY_MARKET + 3, Action.BUY_RESERVED}
        assert not mask[Action.USE_GOLD] and not mask[Action.CONFIRM_PAYMENT]
        return Action.BUY_RESERVED

    adapter = bridge.ArenaAdapter(world.catalog, *_records(world.catalog), choose)
    row = _wire(adapter, world, ((2,), ()))
    assert adapter(row, _mask(50, 3, 14), np.random.default_rng(7)) == 14


def test_discard_translates_three_micro_steps_to_one_v1_action():
    world = _world(_catalog())
    world.phase = Phase.DISCARD_GEMS
    world.players[0].tokens[:] = [3, 3, 3, 2, 1, 1]
    world.bank[:] = [a - b for a, b in zip(world.bank, world.players[0].tokens)]
    choose_colors = iter((5, 0, 0))
    holds = []

    def choose(obs, mask, rng):
        tokens = obs.players[0].tokens
        holds.append(tokens)
        assert set(mask.actions()) == {Action.DISCARD + c for c, n in enumerate(tokens) if n}
        return Action.DISCARD + next(choose_colors)

    adapter = bridge.ArenaAdapter(world.catalog, *_records(world.catalog), choose)
    assert adapter(_wire(adapter, world), _mask(93), np.random.default_rng(3)) == 93
    assert holds == [(3, 3, 3, 2, 1, 1), (3, 3, 3, 2, 1, 0), (2, 3, 3, 2, 1, 0)]


def test_noble_keeps_public_slot_and_checks_local_choice():
    world = _world(_catalog())
    world.phase = Phase.CHOOSE_NOBLE
    world.nobles[:] = [world.catalog.nobles[0], None, None, None, world.catalog.nobles[1]]
    world.players[0].bonuses[0] = 1

    def choose(obs, mask, rng):
        assert obs.nobles == tuple(world.nobles)
        assert set(mask.actions()) == {Action.CHOOSE_NOBLE, Action.CHOOSE_NOBLE + 4}
        return Action.CHOOSE_NOBLE + 4

    adapter = bridge.ArenaAdapter(world.catalog, *_records(world.catalog), choose)
    assert adapter(_wire(adapter, world), _mask(144, 148), np.random.default_rng(5)) == 148


def test_hidden_identity_and_deck_order_do_not_change_the_adapter_decision():
    world = _world(_catalog())
    world.players[1].reserves.append(ReservedCard(world.decks[0].pop(0), True))
    changed = world.clone()
    changed.players[1].reserves[0] = ReservedCard(changed.decks[0].pop(), True)
    changed.decks[0].insert(0, world.players[1].reserves[0].card)
    changed.decks[0].reverse()

    def choose(obs, mask, rng):
        assert obs.players[1].reserves[0].card is None
        assert obs.deck_sizes == tuple(len(deck) for deck in world.decks)
        return rng.choice(tuple(mask.actions()))

    adapter = bridge.ArenaAdapter(world.catalog, *_records(world.catalog), choose)
    original, altered = _wire(adapter, world), _wire(adapter, changed)
    assert original == altered
    # Even an unredacted wire ID is ignored when the opponent's blind flag is set.
    altered[34+115+103] = adapter.card_ids[changed.players[1].reserves[0].card.id]
    assert adapter.decode(original) == adapter.decode(altered)
    assert adapter(original, _mask(45, 46, 55), np.random.default_rng(1)) == adapter(
        altered, _mask(45, 46, 55), np.random.default_rng(1)
    )


def test_v1_never_enables_optional_gold_or_two_pass_endings():
    world = _world(_catalog())
    world.players[0].tokens[:] = [3, 0, 0, 0, 0, 1]
    world.bank[0] -= 3
    world.bank[5] -= 1
    default = WorldState.sample(replace(world.get_observation(0), rules=Rules()), Random(1))
    v1 = WorldState.sample(world.get_observation(0), Random(1))
    default.step(Action.BUY_MARKET + 3)
    v1.step(Action.BUY_MARKET + 3)
    assert default.phase is Phase.CHOOSE_PAYMENT
    assert v1.phase is Phase.MAIN_ACTION and v1.players[0].tokens == [0, 0, 0, 0, 0, 1]
    for rules, terminal in ((Rules(), True), (Rules(splendor_zero_v1=True), False)):
        idle = WorldState.new(Catalog((), ()), seed=1, rules=rules)
        idle.bank[:5] = [0] * 5
        idle.step(Action.PASS)
        idle.step(Action.PASS)
        assert (idle.phase is Phase.TERMINAL) == terminal


@pytest.fixture
def native_v1():
    checkout = environ.get("ARKENSTONE_SPLENDOR_ZERO_REPO")
    if not checkout:
        pytest.skip("set ARKENSTONE_SPLENDOR_ZERO_REPO to a built Splendor-Zero checkout")
    native, _ = bridge._load_arena(Path(checkout))
    from splendor_zero.engine import GameBatch

    cards, nobles = native.cards(), native.nobles()
    catalog = Catalog(
        tuple(Card(8000+13*i, level, points, bonus, tuple(cost))
              for i, (level, bonus, points, cost) in reversed(tuple(enumerate(cards)))),
        tuple(Noble(700+11*i, points, tuple(cost))
              for i, (points, cost) in reversed(tuple(enumerate(nobles)))),
    )
    return native, GameBatch, catalog


def test_real_v1_signature_masks_and_gold_payment(native_v1):
    native, GameBatch, catalog = native_v1
    adapter = bridge.ArenaAdapter(catalog, native.cards(), native.nobles(), None)
    assert tuple(adapter.card_ids[c.id] for c in catalog.cards) == tuple(range(89, -1, -1))
    assert tuple(adapter.noble_ids[n.id] for n in catalog.nobles) == tuple(range(9, -1, -1))

    cost = (3, 0, 0, 0, 0)
    for seed in range(1000):
        batch = GameBatch(2, [seed])
        rows, _ = batch.observations()
        obs, _ = adapter.decode(rows[0])
        slots = [slot for slot, card in enumerate(obs.market) if card is not None and card.cost == cost]
        if slots:
            break
    else:
        pytest.fail("no opening board with a three-white card")
    slot = slots[0]
    for action in (27, 28, 55, 28, 45, 28):
        rows, masks = batch.observations()
        obs, reserve_slots = adapter.decode(rows[0])
        local = WorldState.sample(obs, Random(77))
        translated = {remote for micro, remote in adapter._moves(obs.phase, reserve_slots).items()
                      if local.legal_mask()[micro]}
        assert set(np.flatnonzero(masks[0])) == translated
        assert action in translated
        batch.step([action])
    rows, masks = batch.observations()
    obs, _ = adapter.decode(rows[0])
    assert obs.players[0].tokens == (3, 1, 1, 0, 0, 1)
    local = WorldState.sample(obs, Random(88))
    local.step(Action.BUY_MARKET + slot)
    batch.step([slot])
    rows, _ = batch.observations()
    external, _ = adapter.decode(rows[0])
    assert tuple(local.players[0].tokens) == external.players[0].tokens == (0, 1, 1, 0, 0, 1)
    assert local.active_player == external.active_player == 1


def test_real_v1_full_games_keep_masks_and_settlement_in_sync(native_v1):
    native, GameBatch, catalog = native_v1
    adapter = bridge.ArenaAdapter(catalog, native.cards(), native.nobles(), None)
    phases = set()
    for seed in (17, 92, 113, 286, 422, 536):
        batch = GameBatch(2, [seed])
        for step in range(400):
            rows, masks = batch.observations()
            obs, slots = adapter.decode(rows[0])
            legal = set(np.flatnonzero(masks[0]))
            local = WorldState.sample(obs, Random(seed + step))
            phases.add(local.phase)
            if local.phase is Phase.TERMINAL:
                outcome = batch.outcomes()[0]
                assert outcome == ([0.5, 0.5] if not local.winners else [float(i in local.winners) for i in range(2)])
                assert tuple(p.score for p in local.players) == tuple(batch._native.scores()[0])
                break
            if local.phase is Phase.DISCARD_GEMS:
                tokens = local.players[local.active_player].tokens
                excess = sum(tokens) - 10
                translated = {action for counts, action in adapter.discards.items()
                              if sum(counts) == excess and all(a <= b for a, b in zip(counts, tokens, strict=True))}
            else:
                translated = {remote for micro, remote in adapter._moves(obs.phase, slots).items()
                              if local.legal_mask()[micro]}
            assert translated == legal
            batch.step([batch._native.baseline(0, seed + step, 0)])
        else:
            pytest.fail(f"native baseline game {seed} did not complete")
    assert {Phase.MAIN_ACTION, Phase.DISCARD_GEMS, Phase.TERMINAL} <= phases
