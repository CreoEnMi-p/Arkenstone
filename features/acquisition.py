"""Minimum turns to acquire one resource-priced item in a static market."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product


@dataclass(frozen=True, slots=True)
class CollectionRules:
    hand_limit: int
    distinct_limit: int
    double_min_stock: int | None

    def __post_init__(self) -> None:
        if self.hand_limit < 1 or self.distinct_limit < 1:
            raise ValueError("hand and distinct-collection limits must be positive")
        if self.double_min_stock is not None and self.double_min_stock < 2:
            raise ValueError("collecting two requires a stock threshold of at least two")


def minimum_purchase_turns(
    cost: tuple[int, ...],
    discounts: tuple[int, ...],
    held: tuple[int, ...],
    bank: tuple[int, ...],
    *,
    wild: int,
    wild_collection_turns: int = 0,
    rules: CollectionRules,
) -> int | None:
    """Count collection turns plus the purchase itself. Return None if unreachable.

    The item stays available, discounts are fixed and other players stand still.
    Each wild-collection turn supplies one wildcard, up to the caller's budget
    of available wildcards and legal ways to collect them. Cashing in another
    item to acquire a new discount is outside this single-item calculation.
    """
    net_cost = tuple(max(price - discount, 0) for price, discount in zip(cost, discounts, strict=True))
    needed = tuple(max(price - have, 0) for price, have in zip(net_cost, held, strict=True))
    if len(bank) != len(needed):
        raise ValueError("all resource vectors must have the same length")
    if sum(net_cost) > rules.hand_limit:
        return None

    shortfall = sum(needed) - wild
    if shortfall <= 0:
        return 1
    threshold = rules.double_min_stock
    # Extra stock can affect a double even when it exceeds the remaining cost.
    # Above the threshold for the last useful double, it has no effect on the answer.
    relevant_stock = tuple(
        min(stock, max(gap, threshold + 2 * (gap // 2 - 1))) if threshold and gap >= 2 else min(stock, gap)
        for gap, stock in zip(needed, bank)
    )
    return _collection_turns(needed, relevant_stock, shortfall, min(wild_collection_turns, shortfall), rules)


@lru_cache(maxsize=16_384)
def _collection_turns(
    needed: tuple[int, ...], bank: tuple[int, ...], shortfall: int,
    wild_collection_turns: int, rules: CollectionRules,
) -> int | None:
    if sum(min(gap, stock) for gap, stock in zip(needed, bank)) + wild_collection_turns < shortfall:
        return None

    # For a fixed number of doubles by color, take them first. Stock only
    # decreases for useful takes. Returning a token to enable another double
    # adds at most one net token in that color, which a single take can cover.
    threshold = rules.double_min_stock
    useful_doubles = (
        min(gap // 2, max(0, (stock - threshold) // 2 + 1)) if threshold else 0
        for gap, stock in zip(needed, bank)
    )
    best = shortfall + 1
    for doubles in product(*(range(limit + 1) for limit in useful_doubles)):
        double_turns = sum(doubles)
        if double_turns + 1 >= best:
            continue
        remaining = shortfall - 2 * double_turns
        if remaining <= 0:
            best = min(best, double_turns + 1)
            continue

        available = tuple(
            min(gap, stock) - 2 * count
            for gap, stock, count in zip(needed, bank, doubles)
        )
        # Each distinct take uses at most one token of each color. These caps
        # are sufficient: distribute each color over the least-full turns.
        # Surplus takes can fill compulsory slots and be discarded on overflow.
        earliest = max(0, (remaining - wild_collection_turns + rules.distinct_limit - 1) // rules.distinct_limit)
        for single_turns in range(earliest, min(remaining + 1, best - double_turns)):
            gathered = min(
                single_turns * rules.distinct_limit,
                sum(min(single_turns, stock) for stock in available),
            )
            wild_turns = max(0, remaining - gathered)
            if wild_turns <= wild_collection_turns:
                best = min(best, double_turns + single_turns + wild_turns + 1)

    return best
