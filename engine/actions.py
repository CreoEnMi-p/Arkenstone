"""Stable IDs shared by the engine, policies, and future protocol adapters."""

from dataclasses import dataclass
from enum import IntEnum
from itertools import combinations
from typing import Iterator

from .catalog import COLOR_COUNT, LEVELS

MARKET_WIDTH = 4
MARKET_SLOTS = MARKET_WIDTH * len(LEVELS)
RESERVE_LIMIT = 3
MAX_NOBLES = 5
DISTINCT_LIMIT = 3
TAKE_SETS = tuple(
    colors
    for count in range(1, DISTINCT_LIMIT + 1)
    for colors in combinations(range(COLOR_COUNT), count)
)


class Action(IntEnum):
    TAKE_DISTINCT = 0
    TAKE_DOUBLE = TAKE_DISTINCT + len(TAKE_SETS)
    BUY_MARKET = TAKE_DOUBLE + COLOR_COUNT
    BUY_RESERVED = BUY_MARKET + MARKET_SLOTS
    RESERVE_MARKET = BUY_RESERVED + RESERVE_LIMIT
    RESERVE_DECK = RESERVE_MARKET + MARKET_SLOTS
    PASS = RESERVE_DECK + len(LEVELS)
    DISCARD = PASS + 1
    CHOOSE_NOBLE = DISCARD + COLOR_COUNT + 1
    USE_GOLD = CHOOSE_NOBLE + MAX_NOBLES
    CONFIRM_PAYMENT = USE_GOLD + COLOR_COUNT


ACTION_COUNT = Action.CONFIRM_PAYMENT + 1


@dataclass(frozen=True, slots=True)
class LegalMask:
    bits: int = 0

    def __getitem__(self, action: int) -> bool:
        return 0 <= action < ACTION_COUNT and bool(self.bits & (1 << action))

    def __len__(self) -> int:
        return ACTION_COUNT

    def __iter__(self) -> Iterator[bool]:
        return (self[action] for action in range(ACTION_COUNT))

    def actions(self) -> Iterator[int]:
        bits = self.bits
        while bits:
            bit = bits & -bits
            yield bit.bit_length() - 1
            bits ^= bit


def _take_masks() -> tuple[int, ...]:
    masks = []
    for bank_bits in range(1 << COLOR_COUNT):
        count = min(bank_bits.bit_count(), DISTINCT_LIMIT)
        bits = sum(
            1 << action
            for action, colors in enumerate(TAKE_SETS)
            if len(colors) == count and all(bank_bits & (1 << color) for color in colors)
        )
        masks.append(bits)
    return tuple(masks)


TAKE_MASKS = _take_masks()
