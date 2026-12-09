
"""Bounded replay credit from the actor thread to a single CUDA learner."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Condition

import torch


class AsyncLearner:
    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.condition = Condition()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner")
        self.pending = 0
        self.closed = False
        self.future = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        with self.condition:
            self.pending = 0
            self.closed = True
            self.condition.notify()
        self.executor.shutdown(wait=True)

    def start_wave(self, update):
        self.closed = False
        self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.future = self.executor.submit(self._learn, update)

    def earn(self, steps):
        if self.future.done():
            self.future.result()  # Surface learner failure on the actor thread.
        if steps:
            with self.condition:
                self.pending += steps
                self.condition.notify()

    def end_wave(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        return self.future.result()

    def _learn(self, update):
        losses = Counter()
        total = 0
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            try:
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.pending or self.closed)
                        if not self.pending:
                            break
                        steps = min(self.pending, 8)
                        self.pending -= steps
                    for key, mean in update(steps).items():
                        losses[key] += mean * steps
                    total += steps
            finally:
                self.stream.synchronize()
        return {key: value / total for key, value in losses.items()}
