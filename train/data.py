"""Rollout bookkeeping in player turns and targets from completed games."""

from dataclasses import dataclass, fields

import numpy as np
import torch

from engine import ActorObservation, WorldState
from engine.native import NativeWorld
from nn.encoding import NOBLE_START, OPP_RESERVE_START, PLAYER_START, SELF_RESERVE_START
from nn.models import HORIZONS

IGNORE_TARGET = -100


def entity_ids(obs: ActorObservation) -> tuple[int | None, ...]:
    """IDs in encoder order, including only cards visible to this actor."""
    rows = [None] * PLAYER_START
    for index, card in enumerate(obs.market):
        if card is not None:
            rows[index] = card.id
    for seat, start in ((obs.viewer, SELF_RESERVE_START), (1 - obs.viewer, OPP_RESERVE_START)):
        for index, reserve in enumerate(obs.players[seat].reserves, start):
            if reserve.card is not None:
                rows[index] = reserve.card.id
    for index, noble in enumerate(obs.nobles, NOBLE_START):
        if noble is not None:
            rows[index] = noble.id
    return tuple(rows)


@dataclass(frozen=True)
class Timing:
    completed: tuple[int, int]
    reached: tuple[bool, bool]


@dataclass(frozen=True)
class EpisodeResult:
    completed: tuple[int, int]
    first_hit: tuple[int | None, int | None]
    winners: tuple[int, ...]
    scores: tuple[int, int]
    target: int
    card_owners: dict[int, int] | None = None
    noble_owners: dict[int, int] | None = None

    def outcome(self, seat: int) -> float:
        return 0.0 if not self.winners else (1.0 if seat in self.winners else -1.0)

    def example(self, frame: "Frame") -> "Example":
        seat = frame.seat
        targets, valid = horizon_targets(frame.timing, seat, self.first_hit, self.completed)
        score_diff = (self.scores[seat] - self.scores[1 - seat]) / self.target
        ownership = None
        if frame.entity_ids is not None:
            ownership = tuple(self._owner(index, entity, seat) for index, entity in enumerate(frame.entity_ids))
        return Example(frame, self.outcome(seat), targets, valid, score_diff, ownership)

    def _owner(self, index: int, entity: int | None, seat: int) -> int:
        if entity is None:
            return IGNORE_TARGET
        owners = self.card_owners if index < NOBLE_START else self.noble_owners
        owner = owners.get(entity)
        return 2 if owner is None else int(owner != seat)


class EpisodeTrace:
    def __init__(self, world: WorldState | NativeWorld) -> None:
        self.world = world
        self.completed = [0, 0]
        self.first_hit: list[int | None] = [None, None]

    def timing(self) -> Timing:
        target = self.world.rules.target_points
        return Timing(tuple(self.completed), tuple(score >= target for score in self.world.scores))

    def step(self, action: int) -> None:
        actor = self.world.active_player
        previous_turn = self.world.turn
        self.world.step(action)
        if self.first_hit[actor] is None and self.world.scores[actor] >= self.world.rules.target_points:
            self.first_hit[actor] = self.completed[actor] + 1
        if self.world.turn != previous_turn:
            self.completed[actor] += 1

    def result(self, *, record_owners: bool = False) -> EpisodeResult:
        if self.world.winners is None:
            raise ValueError("outcome requires a completed game")
        cards = nobles = None
        if record_owners:
            players = self.world.get_observation(0).players
            cards = {card.id: seat for seat, player in enumerate(players) for card in player.purchased}
            nobles = {noble.id: seat for seat, player in enumerate(players) for noble in player.nobles}
        return EpisodeResult(tuple(self.completed), tuple(self.first_hit), self.world.winners,
                             self.world.scores, self.world.rules.target_points, cards, nobles)

    def example(self, frame: "Frame") -> "Example":
        return self.result().example(frame)

    def outcome(self, seat: int) -> float:
        return self.result().outcome(seat)


def horizon_targets(
    timing: Timing, actor: int, first_hit: tuple[int | None, int | None], final_completed: tuple[int, int],
) -> tuple[tuple, tuple]:
    """Observed hits label all deadlines. Mask unobserved windows for a censored seat."""
    targets = []
    valid = []
    for seat in (actor, 1 - actor):
        hits = first_hit[seat]
        if timing.reached[seat]:
            targets.append((True,) * len(HORIZONS))
            valid.append((True,) * len(HORIZONS))
        elif hits is not None:
            targets.append(tuple(hits - timing.completed[seat] <= horizon for horizon in HORIZONS))
            valid.append((True,) * len(HORIZONS))
        else:
            targets.append((False,) * len(HORIZONS))
            valid.append(tuple(horizon <= final_completed[seat] - timing.completed[seat] for horizon in HORIZONS))
    return tuple(targets), tuple(valid)


@dataclass(frozen=True)
class Frame:
    tokens: torch.Tensor
    mask: torch.Tensor
    action: int
    seat: int
    timing: Timing
    entity_ids: tuple[int | None, ...] | None = None


@dataclass(frozen=True)
class Example:
    frame: Frame
    outcome: float
    horizons: tuple
    horizon_valid: tuple
    score_diff: float
    ownership: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Batch:
    tokens: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    outcomes: torch.Tensor
    horizons: torch.Tensor
    horizon_valid: torch.Tensor
    score_diffs: torch.Tensor
    ownership: torch.Tensor | None = None
    opp_actions: torch.Tensor | None = None
    search_values: torch.Tensor | None = None

    @classmethod
    def stack(cls, examples: list[Example]) -> "Batch":
        return cls(
            torch.stack([example.frame.tokens for example in examples]),
            torch.stack([example.frame.mask for example in examples]),
            torch.tensor([example.frame.action for example in examples]),
            torch.tensor([example.outcome for example in examples], dtype=torch.float32),
            torch.tensor([example.horizons for example in examples], dtype=torch.float32),
            torch.tensor([example.horizon_valid for example in examples]),
            torch.tensor([example.score_diff for example in examples], dtype=torch.float32),
            (torch.tensor([example.ownership for example in examples], dtype=torch.int8)
             if examples[0].ownership is not None else None),
        )

    def __len__(self) -> int:
        return len(self.actions)

    def take(self, indices: torch.Tensor, device: torch.device) -> "Batch":
        return Batch(**{name: column[indices].to(device) for name, column in self.columns()})

    def columns(self):
        for field in fields(self):
            column = getattr(self, field.name)
            if column is not None:
                yield field.name, column


def opponent_action_targets(seats: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Label every micro-step with the first action on the next opposing turn."""
    next_turns = np.flatnonzero(seats[1:] != seats[:-1]) + 1
    labels = np.full(len(seats), IGNORE_TARGET, dtype=np.int16)
    if next_turns.size:
        labels[:next_turns[-1]] = np.repeat(actions[next_turns], np.diff(next_turns, prepend=0))
    return labels


def next_opponent_actions(frames: tuple[Frame, ...]) -> torch.Tensor:
    seats = np.fromiter((frame.seat for frame in frames), dtype=np.int8, count=len(frames))
    actions = np.fromiter((frame.action for frame in frames), dtype=np.int16, count=len(frames))
    return torch.from_numpy(opponent_action_targets(seats, actions))
