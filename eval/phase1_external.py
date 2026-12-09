"""Shared inference and reporting for the Phase 1 away fixtures."""

from collections import Counter
from hashlib import sha256
import json
from random import Random

from eval.phase1_benchmark import summarize_pairs


def paired_schedule(seed, pairs):
    rng = Random(seed)
    for _ in range(pairs):
        board, policy = rng.getrandbits(63), rng.getrandbits(63)
        yield [(board, policy, seat) for seat in (0, 1)]


def save_result(output, metadata, games):
    times = {
        name: sum(game["policy_seconds_by_seat"][game["contender_seat"] ^ side] for game in games)
        / max(1, sum((game["turns"] + 1 - (game["contender_seat"] ^ side)) // 2 for game in games))
        for side, name in enumerate(("contender", "opponent"))
    }
    data = {**metadata, **summarize_pairs(games, times), "games": games}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(output)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Arkenstone:
    def __init__(self, catalog, checkpoint, device, amp, simulations=64):
        import torch

        from engine.native import NativeBackend, load_native
        from nn.checkpoints import load_checkpoint
        from search.gumbel import SearchConfig

        torch.set_num_threads(1)
        self.model, _ = load_checkpoint(checkpoint, device)
        self.backend = NativeBackend(load_native("rust", color_entities=self.model.config.color_entities), catalog, 12)
        self.amp = amp
        self.search = SearchConfig(simulations, determinization_pool=4)
        self.telemetry = Counter()
        self.cache = {}

    def policy(self, seed):
        from agents.hybrid import HybridAgent
        from agents.neural import NeuralAgent

        return HybridAgent(NeuralAgent(self.model, amp=self.amp), seed=seed, mode="always",
                           endgame=False, search=self.search)

    def choose(self, cases):
        from eval.batch import choose_batch

        return choose_batch([(policy, obs, mask, self.backend.pack(obs)) for policy, obs, mask in cases],
                            self.backend, self.telemetry, self.cache)
