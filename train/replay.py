"""Fixed-capacity replay storage for completed Gumbel-AZ positions."""

from dataclasses import fields
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .data import Batch


class ReplayRing:
    def __init__(self, capacity: int, mmap_path: Path | None = None) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.mmap_path = mmap_path
        self.size = 0
        self.cursor = 0
        self._rows: np.ndarray | None = None

    def __enter__(self) -> "ReplayRing":
        return self

    def __exit__(self, *_exc) -> None:
        # Release the mapping before the enclosing temporary directory is removed.
        self._rows = None

    def append(self, batch: Batch, policy: torch.Tensor, policy_mask: torch.Tensor) -> None:
        if not len(batch):
            return
        columns = {field.name: getattr(batch, field.name).numpy() for field in fields(Batch)}
        columns.update(policy=policy.numpy(), policy_mask=policy_mask.numpy())
        if self._rows is None:
            dtype = np.dtype([(name, values.dtype, values.shape[1:]) for name, values in columns.items()])
            self._rows = (np.empty(self.capacity, dtype=dtype) if self.mmap_path is None else
                          np.lib.format.open_memmap(self.mmap_path, mode="w+", dtype=dtype, shape=(self.capacity,)))
        count = min(len(batch), self.capacity)
        start = (self.cursor + len(batch) - count) % self.capacity
        first = min(count, self.capacity - start)
        for name, values in columns.items():
            values = values[-count:]
            self._rows[name][start:start + first] = values[:first]
            self._rows[name][:count - first] = values[first:]
        self.size = min(self.capacity, self.size + len(batch))
        self.cursor = (self.cursor + len(batch)) % self.capacity

    def sample(self, count: int, device: torch.device) -> tuple[Batch, torch.Tensor, torch.Tensor]:
        if self._rows is None:
            raise ValueError("cannot sample an empty replay")
        indices = torch.randint(self.size, (count,)).numpy()
        rows = self._rows[indices]

        def tensor(name: str) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(rows[name])).to(device)

        return Batch(*(tensor(field.name) for field in fields(Batch))), tensor("policy"), tensor("policy_mask")


class ReplayCredit:
    """Budget replay in sampled positions, including fractional carry across waves."""

    def __init__(self, ratio: float, batch_size: int, balance: Fraction = Fraction(0)) -> None:
        self.ratio = Fraction(str(ratio))
        self.batch_size = batch_size
        self.balance = balance

    def earn(self, examples: int) -> int:
        self.balance += self.ratio * examples
        steps, self.balance = divmod(self.balance, self.batch_size)
        return steps
