"""Immutable development and patron data loaded from external JSON."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

COLORS = ("white", "blue", "green", "red", "black")
COLOR_COUNT = len(COLORS)
GOLD = COLOR_COUNT
LEVELS = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class Card:
    id: int
    level: int
    points: int
    color: int
    cost: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Noble:
    id: int
    points: int
    requirements: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Catalog:
    cards: tuple[Card, ...]
    nobles: tuple[Noble, ...]

    @classmethod
    def load(cls, cards_path: str | Path, nobles_path: str | Path) -> "Catalog":
        cards = _read_array(cards_path)
        nobles = _read_array(nobles_path)
        parsed_cards = []
        for index, card in enumerate(cards):
            try:
                level = _integer(card["level"], "level", 1)
                if level not in LEVELS:
                    raise ValueError(f"unsupported level {level}")
                parsed_cards.append(Card(
                    _integer(card["id"], "id", 0), level,
                    _integer(card["points"], "points", 0), COLORS.index(card["color"]),
                    _vector(card["cost"], "cost"),
                ))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{cards_path}: card #{index + 1}: {exc}") from exc

        parsed_nobles = []
        for index, noble in enumerate(nobles):
            try:
                parsed_nobles.append(Noble(
                    _integer(noble["id"], "id", 0), _integer(noble["points"], "points", 0),
                    _vector(noble["requirements"], "requirements"),
                ))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{nobles_path}: noble #{index + 1}: {exc}") from exc

        for path, entries in ((cards_path, parsed_cards), (nobles_path, parsed_nobles)):
            if len({entry.id for entry in entries}) != len(entries):
                raise ValueError(f"{path}: duplicate IDs")
        if not parsed_cards:
            raise ValueError(f"{cards_path}: expected at least one card")
        return cls(tuple(parsed_cards), tuple(parsed_nobles))

    def validate_standard_counts(self) -> None:
        if Counter(card.level for card in self.cards) != {1: 40, 2: 30, 3: 20} or len(self.nobles) != 10:
            raise ValueError("expected 40/30/20 development cards by level and 10 nobles")


def _read_array(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig") as file:
        rows = json.load(file)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected an array of objects")
    return rows


def _integer(value: object, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _vector(values: object, name: str) -> tuple[int, ...]:
    if not isinstance(values, dict) or values.keys() - set(COLORS):
        raise ValueError(f"{name} must map recognized colors to counts")
    return tuple(_integer(values.get(color, 0), color, 0) for color in COLORS)
