"""Spawned environment workers with central batched network inference."""

from dataclasses import dataclass
from functools import cached_property
from multiprocessing import get_context
from multiprocessing.connection import Connection
from traceback import format_exc
from typing import Callable

import numpy as np
import torch

from agents import GreedyAgent
from engine import ActorObservation, Catalog, LegalMask, WorldState
from engine.native import NativeBackend
from eval.quick_eval import MAX_STEPS_PER_GAME
from nn.encoding import encode_observation

from .data import EpisodeResult, EpisodeTrace, Timing


@dataclass(frozen=True)
class GameSpec:
    index: int
    seed: int
    learner_seat: int
    opponent: str
    learner_seed: int
    opponent_seed: int


@dataclass(frozen=True)
class Request:
    spec: GameSpec
    seat: int
    policy: str
    timing: Timing
    tokens: np.ndarray
    legal: np.ndarray
    source_observation: ActorObservation | None
    mask: LegalMask
    native_position: object | None = None
    backend: NativeBackend | None = None

    @cached_property
    def observation(self) -> ActorObservation | None:
        if self.backend is None:
            return self.source_observation
        return self.backend.unpack(self.native_position)

    @property
    def target_points(self) -> int:
        if self.native_position is not None:
            return self.native_position.target_points
        return self.source_observation.rules.target_points


@dataclass(frozen=True)
class GameResult:
    index: int
    episode: EpisodeResult
    micro_steps: int


@dataclass(frozen=True)
class WorkerFailure:
    traceback: str


def _worker(connection: Connection, catalog: Catalog, physics: bool, include_obs: bool, plan, color_entities: bool,
            record_owners: bool) -> None:
    try:
        torch.set_num_threads(1)
        greedy = GreedyAgent()
        connection.send("ready")
        while True:
            spec = connection.recv()
            if spec is None:
                return
            world = WorldState.new(catalog, seed=spec.seed)
            trace = EpisodeTrace(world)
            for step in range(1, MAX_STEPS_PER_GAME + 1):
                seat = world.active_player
                obs, mask = world.get_observation(seat), world.legal_mask()
                role = "learner" if seat == spec.learner_seat else spec.opponent
                if role == "greedy":
                    action = greedy.select_action(obs, mask)
                else:
                    tokens, legal = encode_observation(obs, mask, use_domain_physics=physics, plan=plan,
                                                        color_entities=color_entities)
                    connection.send(Request(spec, seat, role, trace.timing(), tokens.numpy(), legal.numpy(),
                                            obs if include_obs else None, mask))
                    action = connection.recv()
                    if action is None:
                        return
                trace.step(action)
                if world.winners is not None:
                    episode = trace.result(record_owners=record_owners and spec.opponent == "self")
                    connection.send(GameResult(spec.index, episode, step))
                    break
            else:
                raise RuntimeError(f"worker game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={spec.seed}")
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        connection.send(WorkerFailure(format_exc()))
    finally:
        connection.close()


class ParallelGames:
    backend = None

    def __init__(self, catalog: Catalog, workers: int, *, physics: bool, include_observations: bool = False,
                 plan=None, color_entities: bool = False, record_owners: bool = False) -> None:
        if workers < 1:
            raise ValueError("worker count must be positive")
        self.workers = workers
        self.catalog = catalog
        self.physics = physics
        self.include_observations = include_observations
        self.plan = plan
        self.color_entities = color_entities
        self.record_owners = record_owners
        self.processes = []

    def __enter__(self) -> "ParallelGames":
        context = get_context("spawn")
        try:
            for _ in range(self.workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker,
                                          args=(child, self.catalog, self.physics, self.include_observations,
                                                self.plan, self.color_entities, self.record_owners))
                process.start()
                child.close()
                self.processes.append((parent, process))
            for parent, _ in self.processes:
                ready = parent.recv()
                if isinstance(ready, WorkerFailure):
                    raise RuntimeError(ready.traceback)
                if ready != "ready":
                    raise RuntimeError("unexpected environment worker startup response")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc) -> None:
        for connection, _ in self.processes:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        for connection, process in self.processes:
            connection.close()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
        self.processes.clear()

    def play(self, specs: list[GameSpec], choose: Callable[[list[Request]], list[int]]) -> list[GameResult]:
        waiting = iter(specs)
        active = []
        finished = []
        for entry, spec in zip(self.processes, waiting):
            connection, _ = entry
            connection.send(spec)
            active.append(connection)
        while active:
            batch = []
            ready = []
            continuing = []
            for connection in active:
                response = connection.recv()
                if isinstance(response, WorkerFailure):
                    raise RuntimeError(response.traceback)
                if isinstance(response, GameResult):
                    finished.append(response)
                    spec = next(waiting, None)
                    if spec is not None:
                        connection.send(spec)
                        continuing.append(connection)
                else:
                    batch.append(response)
                    ready.append(connection)
                    continuing.append(connection)
            if batch:
                for connection, action in zip(ready, choose(batch), strict=True):
                    connection.send(action)
            active = continuing
        return sorted(finished, key=lambda result: result.index)


def batch_inputs(requests: list[Request]) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.from_numpy(np.stack([request.tokens for request in requests])),
            torch.from_numpy(np.stack([request.legal for request in requests])))


@dataclass
class _NativeSlot:
    spec: GameSpec
    trace: EpisodeTrace
    steps: int = 0

    def step(self, action: int) -> None:
        if self.steps == MAX_STEPS_PER_GAME:
            raise RuntimeError(f"native game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={self.spec.seed}")
        self.trace.step(action)
        self.steps += 1


class NativeGames:
    """Maintain the same game slots and callback as the Python worker pool."""

    def __init__(self, backend, workers: int, *, physics: bool, color_entities: bool = False,
                 record_owners: bool = False) -> None:
        if workers < 1:
            raise ValueError("worker count must be positive")
        self.backend = backend
        self.workers = workers
        self.physics = physics
        self.color_entities = color_entities
        self.record_owners = record_owners

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def play(self, specs: list[GameSpec], choose: Callable[[list[Request]], list[int]]) -> list[GameResult]:
        def slot(spec):
            return _NativeSlot(spec, EpisodeTrace(self.backend.world(spec.seed)))

        waiting = iter(specs)
        active = [slot(spec) for _, spec in zip(range(self.workers), waiting)]
        finished = []
        greedy = GreedyAgent()
        while active:
            ready = []
            continuing = []
            for game in active:
                spec, world = game.spec, game.trace.world
                while world.winners is None:
                    seat = world.active_player
                    position = world.position()
                    mask = world.legal_mask()
                    role = "learner" if seat == spec.learner_seat else spec.opponent
                    if role != "greedy":
                        ready.append((game, seat, role, position, mask))
                        continuing.append(game)
                        break
                    game.step(greedy.select_action(self.backend.unpack(position), mask))
                else:
                    episode = game.trace.result(record_owners=self.record_owners and spec.opponent == "self")
                    finished.append(GameResult(spec.index, episode, game.steps))
                    next_spec = next(waiting, None)
                    if next_spec is not None:
                        continuing.append(slot(next_spec))
            if ready:
                tokens, masks = self.backend.encode([entry[3] for entry in ready], [entry[4] for entry in ready],
                                                    self.physics, color_entities=self.color_entities)
                requests = [Request(game.spec, seat, role, game.trace.timing(), tokens[row], masks[row], None,
                                    mask, position, self.backend)
                            for row, (game, seat, role, position, mask) in enumerate(ready)]
                for (game, *_), action in zip(ready, choose(requests), strict=True):
                    game.step(action)
            active = continuing
        return sorted(finished, key=lambda result: result.index)
