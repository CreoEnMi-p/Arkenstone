"""Spawned environment workers with central batched network inference."""

from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from traceback import format_exc
from typing import Callable

import numpy as np
import torch

from agents import GreedyAgent
from engine import ActorObservation, Catalog, LegalMask, WorldState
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
    observation: ActorObservation | None
    mask: LegalMask


@dataclass(frozen=True)
class GameResult:
    index: int
    episode: EpisodeResult
    micro_steps: int


@dataclass(frozen=True)
class WorkerFailure:
    traceback: str


def _worker(connection: Connection, catalog: Catalog, physics: bool, include_obs: bool) -> None:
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
                    tokens, legal = encode_observation(obs, mask, use_domain_physics=physics)
                    connection.send(Request(spec, seat, role, trace.timing(), tokens.numpy(), legal.numpy(),
                                            obs if include_obs else None, mask))
                    action = connection.recv()
                    if action is None:
                        return
                trace.step(action)
                if world.winners is not None:
                    connection.send(GameResult(spec.index, trace.result(), step))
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
    def __init__(self, catalog: Catalog, workers: int, *, physics: bool, include_observations: bool = False) -> None:
        if workers < 1:
            raise ValueError("worker count must be positive")
        self.workers = workers
        self.catalog = catalog
        self.physics = physics
        self.include_observations = include_observations
        self.processes = []

    def __enter__(self) -> "ParallelGames":
        context = get_context("spawn")
        try:
            for _ in range(self.workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, self.catalog, self.physics, self.include_observations))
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
