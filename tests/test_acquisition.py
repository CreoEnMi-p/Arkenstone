from collections import deque
from itertools import combinations
from random import Random

import pytest

from features import CollectionRules, minimum_purchase_turns


@pytest.mark.parametrize(
    ("cost", "discounts", "held", "bank", "wild", "reserves", "expected"),
    [
        ((3, 2), (1, 0), (1, 1), (0, 0), 2, 0, 1),
        ((2, 1), (0, 0), (0, 0), (4, 1), 0, 0, 3),
        ((2, 0), (0, 0), (0, 0), (3, 4), 0, 0, 3),
        ((2, 2, 1), (0, 0, 0), (0, 0, 0), (4, 4, 4), 0, 0, 3),
        ((0, 2), (0, 0), (5, 0), (1, 4), 0, 0, 2),
        ((1, 1), (0, 0), (0, 0), (1, 0), 0, 1, 3),
        ((1, 1), (0, 0), (0, 0), (1, 0), 0, 0, None),
        ((3, 3), (0, 0), (0, 0), (4, 4), 0, 0, None),
    ],
)
def test_minimum_purchase_turns(cost, discounts, held, bank, wild, reserves, expected):
    rules = CollectionRules(hand_limit=5, distinct_limit=3, double_min_stock=4)
    assert minimum_purchase_turns(
        cost, discounts, held, bank, wild=wild, wild_collection_turns=reserves, rules=rules
    ) == expected


def test_stock_matching_double_thresholds_preserves_collection_turns():
    rules = CollectionRules(hand_limit=10, distinct_limit=3, double_min_stock=4)
    turns = [minimum_purchase_turns((4,), (0,), (0,), (stock,), wild=0, rules=rules) for stock in (5, 6, 20)]
    assert turns == [4, 3, 3]


def _exhaustive_turns(cost, held, bank, wild, reserves, rules):
    """Independent breadth-first oracle that enumerates actual takes and returns."""
    color_count = len(held)
    total = tuple(have + stock for have, stock in zip(held, bank))
    initial = (held + (wild,), reserves)
    queue = deque([(initial, 1)])
    visited = {initial}
    while queue:
        (hand, remaining_reserves), turns = queue.popleft()
        if sum(max(0, price - have) for price, have in zip(cost, hand)) <= hand[-1]:
            return turns

        stock = tuple(supply - have for supply, have in zip(total, hand))
        colors = [color for color, count in enumerate(stock) if count]
        takes = [(take, 0) for take in combinations(colors, min(len(colors), rules.distinct_limit))]
        if rules.double_min_stock is not None:
            takes.extend(((color, color), 0) for color in colors if stock[color] >= rules.double_min_stock)
        if remaining_reserves:
            takes.append(((color_count,), 1))
        for take, spent in takes:
            collected = tuple(hand[color] + take.count(color) for color in range(color_count + 1))
            tokens = [color for color, count in enumerate(collected) for _ in range(count)]
            for discard in set(combinations(tokens, max(0, len(tokens) - rules.hand_limit))):
                new_hand = tuple(value - discard.count(color) for color, value in enumerate(collected))
                new_state = (new_hand, remaining_reserves - spent)
                if new_state not in visited:
                    visited.add(new_state)
                    queue.append((new_state, turns + 1))
    return None


def test_minimum_purchase_turns_matches_exhaustive_oracle():
    rng = Random(3137)
    checked = 0
    while checked < 600:
        rules = CollectionRules(rng.randrange(2, 7), rng.randrange(1, 4), rng.choice((None, 2, 3, 4)))
        held = tuple(rng.randrange(3) for _ in range(3))
        wild = rng.randrange(2)
        if sum(held) + wild > rules.hand_limit:
            continue

        cost = tuple(rng.randrange(5) for _ in held)
        discounts = tuple(rng.randrange(2) for _ in held)
        net = tuple(max(0, price - discount) for price, discount in zip(cost, discounts))
        bank = tuple(rng.randrange(5) for _ in held)
        reserves = rng.randrange(3)
        observed = minimum_purchase_turns(
            cost, discounts, held, bank, wild=wild, wild_collection_turns=reserves, rules=rules
        )
        expected = _exhaustive_turns(net, held, bank, wild, reserves, rules)
        assert observed == expected, (cost, discounts, held, bank, wild, reserves, rules)
        checked += 1
