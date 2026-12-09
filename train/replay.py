"""Fixed-capacity replay storage for completed Gumbel-AZ positions."""

from fractions import Fraction
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .data import Batch


class ReplayRing:
    def __init__(self, capacity: int, mmap_path: Path | None = None, *,
                 window_scale: float = 0.0, seen: int = 0, expansion=None) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.mmap_path = mmap_path
        self.size = 0
        self.cursor = 0
        self.seen = seen
        self.window_scale = window_scale
        self.expansion = expansion
        self._lock = Lock()
        self._rows: np.ndarray | None = None

    @property
    def window(self) -> int:
        if not self.size or not self.window_scale:
            return self.size
        return min(self.size, max(1, int(self.window_scale * self.seen ** 0.75)))

    def __enter__(self) -> "ReplayRing":
        return self

    def __exit__(self, *_exc) -> None:
        # Release the mapping before the enclosing temporary directory is removed.
        self._rows = None

    def append(self, batch: Batch, policy: torch.Tensor, policy_mask: torch.Tensor) -> None:
        if not len(batch):
            return
        columns = {name: column.numpy() for name, column in batch.columns()}
        columns.update(policy=policy.numpy(), policy_mask=policy_mask.numpy())
        self.append_columns(columns)

    def append_columns(self, columns) -> None:
        with self._lock:
            self._append_columns(columns)

    def _append_columns(self, columns) -> None:
        total = len(columns["actions"])
        if not total:
            return
        if self._rows is None:
            dtype = np.dtype([(name, values.dtype, values.shape[1:]) for name, values in columns.items()])
            self._rows = (np.empty(self.capacity, dtype=dtype) if self.mmap_path is None else
                          np.lib.format.open_memmap(self.mmap_path, mode="w+", dtype=dtype, shape=(self.capacity,)))
        elif tuple(columns) != self._rows.dtype.names:
            raise ValueError("replay target columns must stay consistent within a run")
        count = min(total, self.capacity)
        start = (self.cursor + total - count) % self.capacity
        first = min(count, self.capacity - start)
        for name, values in columns.items():
            values = values[-count:]
            self._rows[name][start:start + first] = values[:first]
            self._rows[name][:count - first] = values[first:]
        self.size = min(self.capacity, self.size + total)
        self.cursor = (self.cursor + total) % self.capacity
        self.seen += total

    def sample(self, count: int, device: torch.device) -> tuple[Batch, torch.Tensor, torch.Tensor]:
        with self._lock:
            if self._rows is None:
                raise ValueError("cannot sample an empty replay")
            indices = torch.randint(self.window, (count,)).numpy()
            if self.window_scale:
                indices = (self.cursor - self.window + indices) % self.capacity
            rows = self._rows[indices]

        def tensor(name: str) -> torch.Tensor:
            # NumPy can mark a one-row structured view contiguous despite an
            # outer stride that PyTorch cannot represent for that column dtype.
            return torch.from_numpy(rows[name].copy()).to(device)

        columns = {name: tensor(name) for name in rows.dtype.names if name not in ("policy", "policy_mask")}
        if self.expansion is not None:
            columns["tokens"] = self.expansion(columns["tokens"])
        return Batch(**columns), tensor("policy"), tensor("policy_mask")

    def recent_value_batch(self, positions: int, limit: int, device: torch.device):
        """Take evenly spaced rows from the retained part of the latest wave."""
        with self._lock:
            available = min(self.size, positions)
            if available == 0:
                return None
            count = min(available, limit)
            offsets = (2 * np.arange(count) + 1) * available // (2 * count)
            indices = (self.cursor - available + offsets) % self.capacity
            rows = self._rows[indices]
        return tuple(torch.from_numpy(rows[name].copy()).to(device)
                     for name in ("tokens", "masks", "outcomes"))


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
