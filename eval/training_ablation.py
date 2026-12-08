"""Compare two fixed-budget training checkpoints on independent paired boards."""

import argparse
from collections import Counter
from hashlib import sha256
from math import log, log1p
from pathlib import Path
from random import Random

from agents.neural import NeuralAgent
from engine.catalog_cli import load_catalog
from engine.native import NativeBackend, add_backend_arg, load_native
from nn.checkpoints import load_checkpoint
from nn.native_inference import NativeEvaluator
from search.gumbel import SearchConfig
from train.common import add_runtime_args, configure_runtime, write_json
from train.gumbel_az import _decide
from train.parallel import GameSpec, NativeGames, ParallelGames


P0 = 0.5
P1 = 1 / (1 + 10 ** (-20 / 400))
ALPHA = BETA = 0.05


def paired_log_ratio(score: float) -> float:
    """One update for the mean of both seat scores, including half credit for draws."""
    # This likelihood factor interpolates between the binary endpoints. Under H0
    # it has expectation at most one, and under H1 its reciprocal does too (by
    # the secant bound for the convex reciprocal on [0, 1]).
    return log1p((P1 - P0) * (score - P0) / (P0 * (1 - P0)))


class Calibration:
    def __init__(self):
        self.buckets = [[0, 0.0, 0.0] for _ in range(10)]
        self.squared_error = 0.0

    def add(self, values, outcome):
        target = (outcome + 1) / 2
        for value in values:
            probability = (value + 1) / 2
            self.squared_error += (probability - target) ** 2
            bucket = self.buckets[min(9, int(probability * 10))]
            bucket[0] += 1
            bucket[1] += probability
            bucket[2] += target

    def report(self):
        count = sum(bucket[0] for bucket in self.buckets)
        return {"positions": count, "brier": self.squared_error / count if count else None,
                "ece": sum(abs(predicted - actual) for _, predicted, actual in self.buckets) / count if count else None,
                "bins": [{"positions": n, "mean_prediction": predicted / n, "mean_outcome": actual / n}
                         if n else {"positions": 0} for n, predicted, actual in self.buckets]}


def compare(pool, agents, search, seed, pairs, batch_pairs, progress):
    rng = Random(seed)
    evaluators = {role: NativeEvaluator(agent) for role, agent in agents.items()} if pool.backend else {}
    calibration = {role: Calibration() for role in agents}
    records = []
    results = Counter()
    llr = 0.0
    decision = "inconclusive"
    played_pairs = 0
    with pool:
        for start in range(0, pairs, batch_pairs):
            specs = []
            for _ in range(min(batch_pairs, pairs - start)):
                board, learner, rival = (rng.getrandbits(64) for _ in range(3))
                index = len(specs)
                specs.extend(GameSpec(index + seat, board, seat, "reference", learner, rival) for seat in (0, 1))
            streams = {(spec.index, role): Random(policy_seed) for spec in specs
                       for role, policy_seed in (("learner", spec.learner_seed), ("reference", spec.opponent_seed))}
            predictions = {key: [] for key in streams}
            telemetry = Counter()

            def choose(requests):
                actions = {}
                for role, agent in agents.items():
                    group = [request for request in requests if request.policy == role]
                    if not group:
                        continue
                    local = [streams[(request.spec.index, role)] for request in group]
                    decisions = _decide(group, agent, [search] * len(group), local, telemetry,
                                        endgame=False, backend=pool.backend, evaluator=evaluators.get(role))
                    for request, choice in zip(group, decisions, strict=True):
                        index = request.spec.index
                        actions[index] = choice.action
                        if choice.root_value is not None:
                            predictions[(index, role)].append(choice.root_value)
                return [actions[request.spec.index] for request in requests]

            games = pool.play(specs, choose)
            played_pairs += len(games) // 2
            for index in range(0, len(games), 2):
                pair = []
                for game, spec in zip(games[index:index + 2], specs[index:index + 2], strict=True):
                    z = game.episode.outcome(spec.learner_seat)
                    results[z] += 1
                    calibration["learner"].add(predictions[(spec.index, "learner")], z)
                    calibration["reference"].add(predictions[(spec.index, "reference")], -z)
                    pair.append({"seat": spec.learner_seat, "outcome": z, "scores": game.episode.scores})
                score = (2 + sum(row["outcome"] for row in pair)) / 4
                llr += paired_log_ratio(score)
                records.append({"board": specs[index].seed, "learner_seed": specs[index].learner_seed,
                                "reference_seed": specs[index].opponent_seed, "games": pair, "llr": llr})
                if llr >= log(1 / ALPHA):
                    decision = "accept_h1"
                    break
                if llr <= log(BETA):
                    decision = "accept_h0"
                    break
            progress({"pairs": len(records), "played_pairs": played_pairs, "llr": llr, "status": decision,
                      "wins": results[1], "draws": results[0], "losses": results[-1], "results": records,
                      "calibration": {role: value.report() for role, value in calibration.items()}})
            if decision != "inconclusive":
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    add_backend_arg(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=1024)
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--simulations", type=int, default=16)
    args = parser.parse_args(argv)
    if min(args.pairs, args.batch_pairs, args.workers, args.simulations) < 1:
        parser.error("pair, worker and simulation counts must be positive")
    if args.rust_threads is not None and args.rust_threads < 1:
        parser.error("--rust-threads must be positive")
    if args.cards is None or args.nobles is None:
        parser.error("paired acceptance requires the external standard catalog")
    args.standard_counts = True
    catalog, _ = load_catalog(args, parser)
    device = configure_runtime(args, parser)
    paths = {"learner": args.checkpoint, "reference": args.baseline}
    agents = {}
    for role, path in paths.items():
        model, metadata = load_checkpoint(path, device)
        if args.seed == metadata["seed"]:
            parser.error("evaluation seed must differ from both training seeds")
        agents[role] = NeuralAgent(model, amp=args.amp)
    encoding = {(agent.model.config.physics_enabled, agent.model.config.color_entities, agent.model.config.plan)
                for agent in agents.values()}
    if len(encoding) != 1:
        parser.error("the training-signal ablation requires identical input encoding")
    physics, colors, plan = encoding.pop()
    if plan is not None and args.backend == "rust":
        parser.error("plan encoding requires the Python backend")
    try:
        native = load_native("python" if plan is not None else args.backend, color_entities=colors)
    except RuntimeError as error:
        parser.error(str(error))
    workers = min(args.workers, 2 * min(args.pairs, args.batch_pairs))
    if native is not None:
        pool = NativeGames(NativeBackend(native, catalog, args.rust_threads), workers,
                           physics=physics, color_entities=colors)
    else:
        pool = ParallelGames(catalog, workers, physics=physics, color_entities=colors, plan=plan,
                             include_observations=True)
    header = {"seed": args.seed, "checkpoint_sha256": {role: sha256(path.read_bytes()).hexdigest()
                                                       for role, path in paths.items()},
              "catalog_sha256": {name: sha256(getattr(args, name).read_bytes()).hexdigest()
                                 for name in ("cards", "nobles")},
              "simulations": args.simulations, "backend": "rust" if native is not None else "python",
              "h0_elo": 0, "h1_elo": 20, "alpha": ALPHA, "beta": BETA}

    def progress(report):
        write_json(args.output_dir / "training_ablation.json", {**header, **report})
        print(f"{report['pairs']} pairs: LLR {report['llr']:+.3f}, {report['status']}", flush=True)

    compare(pool, agents, SearchConfig(args.simulations, gumbel_scale=0), args.seed,
            args.pairs, args.batch_pairs, progress)


if __name__ == "__main__":
    main()
