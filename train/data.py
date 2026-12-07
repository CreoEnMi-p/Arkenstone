"""Rollout bookkeeping in player turns and targets from completed games."""

from dataclasses import dataclass, fields

import torch

from engine import WorldState
from engine.native import NativeWorld
from nn.models import HORIZONS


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

    def outcome(self, seat: int) -> float:
        return 0.0 if not self.winners else (1.0 if seat in self.winners else -1.0)

    def example(self, frame: "Frame") -> "Example":
        seat = frame.seat
        targets, valid = horizon_targets(frame.timing, seat, self.first_hit, self.completed)
        score_diff = (self.scores[seat] - self.scores[1 - seat]) / self.target
        return Example(frame, self.outcome(seat), targets, valid, score_diff)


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

    def result(self) -> EpisodeResult:
        if self.world.winners is None:
            raise ValueError("outcome requires a completed game")
        return EpisodeResult(tuple(self.completed), tuple(self.first_hit), self.world.winners,
                             self.world.scores, self.world.rules.target_points)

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


@dataclass(frozen=True)
class Example:
    frame: Frame
    outcome: float
    horizons: tuple
    horizon_valid: tuple
    score_diff: float


@dataclass(frozen=True)
class Batch:
    tokens: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    outcomes: torch.Tensor
    horizons: torch.Tensor
    horizon_valid: torch.Tensor
    score_diffs: torch.Tensor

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
        )

    def __len__(self) -> int:
        return len(self.actions)

    def take(self, indices: torch.Tensor, device: torch.device) -> "Batch":
        return Batch(*(getattr(self, field.name)[indices].to(device) for field in fields(self)))
