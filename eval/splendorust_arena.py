"""Paired Arkenstone vs the neural SplendoRust worker under standard rules."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations_with_replacement, islice, product
import json
from pathlib import Path
from random import Random
from socket import socket
from subprocess import PIPE, Popen
import sys
from threading import Thread
from time import perf_counter

from engine import Action, ActorObservation, Catalog, LegalMask, Phase, Rules, WorldState
from engine.actions import TAKE_SETS
from engine.state import Payment, PlayerObservation, ReserveObservation, minimum_payment
from eval.phase1_external import Arkenstone, digest, paired_schedule, save_result
from eval.splendor_ref_arena import card_signature, noble_signature
from eval.splendor_zero_adapter import _match_catalog

TAKES = tuple(tuple(colors.count(i) for i in range(5)) for colors in TAKE_SETS)
EMPTY = 255
DONE = 124
STAGES = {"main": Phase.MAIN_ACTION, "pay_market": Phase.CHOOSE_PAYMENT, "pay_reserve": Phase.CHOOSE_PAYMENT,
          "return": Phase.DISCARD_GEMS, "noble": Phase.CHOOSE_NOBLE, "terminal": Phase.TERMINAL}


def command(tag, values):
    return tuple([tag, *values] + [0] * (6 - len(values)))


def set_bits(value, size):
    return [i for i in range(size) if value & (1 << i)]


class Bridge:
    def __init__(self, catalog, wire):
        self.catalog = catalog
        self.cards = _match_catalog(
            [(card_signature(c), c) for c in catalog.cards],
            [(level, bonus, points, tuple(cost)) for level, bonus, points, cost in wire["cards"]], "card",
        )
        self.nobles = _match_catalog(
            [(noble_signature(n), n) for n in catalog.nobles],
            [(3, tuple(cost)) for cost in wire["nobles"]], "noble",
        )
        self.card_ids = {c.id: i for i, c in enumerate(self.cards)}
        self.noble_ids = {n.id: i for i, n in enumerate(self.nobles)}

    def setup(self, world, policy_seed, seat):
        return {
            "decks": [[self.card_ids[c.id] for c in (*world.market[i*4:i*4+4], *reversed(deck))]
                      for i, deck in enumerate(world.decks)],
            "nobles": [self.noble_ids[n.id] for n in world.nobles],
            "seed": policy_seed, "seat": seat,
        }

    def decode_view(self, frame):
        market = tuple(None if i == EMPTY else self.cards[i] for i in frame["market"])
        nobles = tuple(self.nobles[i] for i in set_bits(frame["nobles"], len(self.nobles)))
        players = []
        for p in frame["players"]:
            reserves = tuple(ReserveObservation(tier + 1, None if card == EMPTY else self.cards[card], not public)
                             for card, tier, public in p["reserved"])
            players.append(PlayerObservation(tuple(p["tokens"]), tuple(p["bonuses"]),
                                             tuple(self.cards[i] for i in p["owned"]), reserves,
                                             tuple(self.nobles[i] for i in set_bits(p["nobles"], len(self.nobles))),
                                             p["score"]))
        payment = None
        phase = STAGES[frame["phase"]]
        if phase is Phase.CHOOSE_PAYMENT:
            slot, player = frame["slot"], players[frame["actor"]]
            reserved = frame["phase"] == "pay_reserve"
            card = player.reserves[slot].card if reserved else market[slot]
            move = (Action.BUY_RESERVED if reserved else Action.BUY_MARKET) + slot
            payment = Payment(move, minimum_payment(card, player.bonuses, player.tokens))
        return ActorObservation(self.catalog, Rules(), frame["viewer"], frame["actor"], 0, frame["turn"], phase,
                                market, tuple(frame["remaining"]), nobles, tuple(frame["bank"]),
                                tuple(players), payment, 0, None)

    def moves(self, view, mask):
        """
        Two engines share main and noble actions. Complete returns and payments
        are checked separately because their wire encodings aggregate microsteps.
        """
        mapped = {}
        for action in mask.actions():
            if view.phase is Phase.CHOOSE_NOBLE:
                mapped[action] = command(7, [self.noble_ids[view.nobles[action - Action.CHOOSE_NOBLE].id]])
            elif action < Action.TAKE_DOUBLE:
                mapped[action] = command(0, TAKES[action])
            elif action < Action.BUY_MARKET:
                mapped[action] = command(0, [2 if i == action - Action.TAKE_DOUBLE else 0 for i in range(5)])
            elif action < Action.BUY_RESERVED:
                mapped[action] = command(3, [action - Action.BUY_MARKET])
            elif action < Action.RESERVE_MARKET:
                mapped[action] = command(4, [action - Action.BUY_RESERVED])
            elif action < Action.RESERVE_DECK:
                mapped[action] = command(1, [action - Action.RESERVE_MARKET])
            elif action < Action.PASS:
                mapped[action] = command(2, [action - Action.RESERVE_DECK])
            elif action != Action.PASS:
                raise ValueError("unexpected action in a main or noble phase")
        return mapped


def aggregate_options(obs):
    player = obs.players[obs.active_player]
    if obs.phase is Phase.DISCARD_GEMS:
        counts = player.tokens
        returns = combinations_with_replacement(range(6), sum(counts) - 10)
        vectors = (tuple(combo.count(i) for i in range(6)) for combo in returns)
        return {command(6, vector) for vector in vectors if all(a <= b for a, b in zip(vector, counts, strict=True))}
    baseline = obs.payment.tokens
    return {command(5, [base - gold for base, gold in zip(baseline, replacements)])
            for replacements in product(*(range(count + 1) for count in baseline[:5]))
            if sum(replacements) <= player.tokens[5] - baseline[5]}


def items(view):
    players = tuple((p.tokens, p.bonuses, frozenset(p.purchased), p.reserves, frozenset(p.nobles), p.score)
                    for p in view.players)
    return (view.active_player, view.turn, view.bank, view.market, view.deck_sizes,
            frozenset(n for n in view.nobles if n is not None), players)


def check_mask(bridge, obs, world, legal):
    if obs.phase in (Phase.CHOOSE_PAYMENT, Phase.DISCARD_GEMS):
        expected = aggregate_options(obs)
    else:
        expected = set(bridge.moves(obs, world.legal_mask()).values())
    if expected != legal:
        raise ValueError(f"legal choices differ at turn {obs.turn}, phase {obs.phase.value}: "
                         f"only Arkenstone {expected - legal}, only SplendoRust {legal - expected}")


def audit_move(bridge, mirror, before, reply):
    """Replay the chosen wire action on Arkenstone's independently retained deck."""
    move = tuple(reply["move"])
    tag = move[0]
    if tag in (3, 4):
        # SplendoRust exposes even forced payments as a separate wire phase.
        return
    if tag == 5:
        player = mirror.players[mirror.active_player]
        old = player.tokens[:]
        mirror.step((Action.BUY_MARKET if before["phase"] == "pay_market" else Action.BUY_RESERVED) + before["slot"])
        if mirror.phase is Phase.CHOOSE_PAYMENT:
            for color, paid in enumerate(move[1:6]):
                for _ in range(mirror.payment.tokens[color] - paid):
                    mirror.step(int(Action.USE_GOLD + color))
            mirror.step(int(Action.CONFIRM_PAYMENT))
        assert tuple(a - b for a, b in zip(old[:5], player.tokens[:5])) == move[1:6]
    elif tag == 6:
        for color, count in enumerate(move[1:]):
            for _ in range(count):
                mirror.step(int(Action.DISCARD + color))
    else:
        obs = mirror.get_observation(mirror.active_player)
        inverse = {v: k for k, v in bridge.moves(obs, mirror.legal_mask()).items()}
        mirror.step(int(inverse[move]))
    for seat, frame in enumerate(reply["views"]):
        actual = bridge.decode_view(frame)
        expected = mirror.get_observation(seat)
        if (items(actual), actual.phase) != (items(expected), expected.phase):
            raise ValueError(f"Synchronized state diverged at seat {seat}, turn {actual.turn}, move {move}")
    mask = reply["status"]["winner_mask"]
    if mask is not None:
        assert tuple(set_bits(mask, 2)) == (mirror.winners or ()) or (mask == 3 and mirror.winners == ())


class Worker:
    def __init__(self, process):
        self.process = process

    def ask(self, **request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("SplendoRust worker exited during " + request["op"])
        return json.loads(response)


def decisions(bridge, engine, specs, policies, statuses, rngs, audit):
    moves = [None] * len(specs)
    pending = {}
    start = perf_counter()
    for index, (status, (_, _, seat)) in enumerate(zip(statuses, specs, strict=True)):
        frame, legal = status["view"], set(map(tuple, status["legal"]))
        if not legal or frame["turn"] >= DONE:
            continue
        own = frame["actor"] == seat
        if own or audit:
            view = bridge.decode_view(frame)
            world = WorldState.sample(view, rngs[index] if own else Random(frame["turn"]))
            if audit:
                check_mask(bridge, view, world, legal)
            if own:
                pending[index] = (world, legal, [0] * 6)
    seconds = [0.0] * len(specs)
    while pending:
        cases = [(policies[i], world.get_observation(world.active_player), world.legal_mask())
                 for i, (world, _, _) in pending.items()]
        actions = engine.choose(cases)
        latency = perf_counter() - start
        for (index, (world, legal, returned)), (_, obs, mask), action in zip(
            tuple(pending.items()), cases, actions, strict=True,
        ):
            seconds[index] += latency
            if not mask[action]:
                raise ValueError(f"Arkenstone selected illegal microstep {action}")
            if obs.phase in (Phase.MAIN_ACTION, Phase.CHOOSE_NOBLE):
                move = bridge.moves(obs, mask)[action]
            elif obs.phase is Phase.CHOOSE_PAYMENT and action == Action.CONFIRM_PAYMENT:
                move = command(5, obs.payment.tokens[:5])
            else:
                if obs.phase is Phase.DISCARD_GEMS:
                    returned[action - Action.DISCARD] += 1
                world.step(int(action))
                if world.phase is obs.phase:
                    continue
                move = command(6, returned)
            if move not in legal:
                raise ValueError(f"translated action {move} is illegal in SplendoRust")
            moves[index] = move
            del pending[index]
        start = perf_counter()
    return moves, seconds


def run_batch(worker, bridge, engine, specs, *, audit=False, probe=False):
    started = perf_counter()
    worlds = [WorldState.new(bridge.catalog, seed=seed) for seed, _, _ in specs]
    setups = [bridge.setup(world, policy_seed, seat) for world, (_, policy_seed, seat) in zip(worlds, specs)]
    policies = [engine.policy(seed) for _, seed, _ in specs]
    rngs = [Random(seed) for _, seed, _ in specs]
    statuses = worker.ask(op="start", games=setups)
    elapsed = [0.0] * len(specs)
    checks = 0
    while any(s["legal"] and s["view"]["turn"] < DONE for s in statuses):
        moves, seconds = decisions(bridge, engine, specs, policies, statuses, rngs, audit)
        replies = worker.ask(op="step", moves=moves, audit=audit)
        for i, reply in enumerate(replies):
            elapsed[i] += seconds[i]
            if audit and "move" in reply:
                audit_move(bridge, worlds[i], statuses[i]["view"], reply)
                checks += 1
        statuses = [reply["status"] for reply in replies]
        if probe and all(s["simulations"] for s in statuses):
            return {"tables": len(statuses), "opponent_simulations_completed": sum(s["simulations"] for s in statuses),
                    "inferences": sum(s["inferences"] for s in statuses),
                    "opponent_seconds": sum(s["opponent_seconds"] for s in statuses),
                    "wall_seconds": perf_counter() - started}
    games = []
    for (seed, _, seat), s, own_s in zip(specs, statuses, elapsed, strict=True):
        scores = [p["score"] for p in s["view"]["players"]]
        mask = s["winner_mask"]
        outcome = ("deadlocks" if mask is None else "draws" if mask == 3 else
                   "wins" if mask & (1 << seat) else "losses")
        times = [own_s, s["opponent_seconds"]]
        games.append({
            "board_seed": seed, "contender_seat": seat, "outcome": outcome,
            "reason": ("turn_limit" if s["view"]["turn"] >= DONE else "no_legal_action") if mask is None else "score",
            "scores": scores, "score_diff": scores[seat] - scores[1-seat], "turns": s["view"]["turn"],
            "policy_seconds_by_seat": times if seat == 0 else times[::-1],
            "opponent_simulations": s["simulations"], "opponent_inferences": s["inferences"],
        })
    return games, checks



def drain_service(output, log):
    for line in output:
        log.write(line)
        log.flush()


@contextmanager
def opponent_runtime(args):
    if args.cuda_service is None:
        yield args.weights, "native Rust FP32 CPU"
        return

    model = args.torch_weights.resolve()
    expected = "ef8a4521cd6c03c7075f15efee23f4cde6ec94d1b5398765cf0c24a09ad745cb"
    if digest(model) != expected:
        raise ValueError("expected the frozen Entity Transformer PyTorch runtime checkpoint")
    with socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    entry = args.cuda_service / "research" / "architecture_pivots" / "service.py"
    runtime = args.output.with_suffix(".remote.bin")
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.write_bytes(b"SPREMOTE" + f"127.0.0.1:{port}\n0\n{expected}\n0\n".encode())
    argv = [sys.executable, "-m", "eval.splendorust_service", str(entry.resolve()), "--model", f"0:{model}", "--device", "cuda",
            "--port", str(port), "--batch", str(args.service_batch), "--delay-ms", str(args.service_delay_ms),
            "--fast-entities"]
    if args.cuda_graph:
        argv.append("--capture-fixed-batch")
    with Popen(argv, stdout=PIPE, text=True, encoding="utf-8") as process:
        try:
            ready = json.loads(process.stdout.readline())
            if not ready.get("ready") or ready["models"]["0"]["sha256"] != expected:
                raise RuntimeError("SplendoRust inference service did not bind the frozen model")
            with args.output.with_suffix(".service.log").open("w", encoding="utf-8") as log:
                log.write(json.dumps(ready) + "\n")
                log.flush()
                drain = Thread(target=drain_service, args=(process.stdout, log), daemon=True)
                drain.start()
                try:
                    mode = "CUDA Graph" if args.cuda_graph else "eager"
                    yield runtime, f"SplendoRust public tensor service, PyTorch CUDA FP32 {mode}"
                finally:
                    if process.poll() is None:
                        process.terminate()
                    drain.join()
        finally:
            if process.poll() is None:
                process.terminate()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "weights", "checkpoint", "cards", "nobles", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=40122101)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--opponent-simulations", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--cuda-service", type=Path, help="Pinned SplendoRust checkout for its local inference service")
    parser.add_argument("--torch-weights", type=Path, help="Decompressed official runtime checkpoint for the service")
    parser.add_argument("--cuda-graph", action="store_true", help="Replay fixed-size opponent inference batches")
    parser.add_argument("--service-batch", type=int, default=16)
    parser.add_argument("--service-delay-ms", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.opponent_simulations is None:
        args.opponent_simulations = args.simulations
    if min(args.pairs, args.batch_pairs, args.threads, args.simulations, args.opponent_simulations) < 1:
        parser.error("expected positive counts")
    if args.service_batch < 1 or args.service_delay_ms < 0:
        parser.error("expected a positive service batch size and nonnegative batching delay")
    if args.cuda_graph and args.cuda_service is None:
        parser.error("--cuda-graph requires the local CUDA service")
    if (args.cuda_service is None) != (args.torch_weights is None):
        parser.error("--cuda-service and --torch-weights must be supplied together")
    if digest(args.weights) != "57f6e227f8ac0382b7fa67dba6b58ec6663d1f635c7b9f583937867cd6692deb":
        parser.error("expected the frozen Entity Transformer strength-champion weights")
    catalog = Catalog.load(args.cards, args.nobles)
    engine = Arkenstone(catalog, args.checkpoint, args.device, args.amp, args.simulations)
    schedule = paired_schedule(args.seed, args.pairs)
    games, checks = [], 0
    metadata = {
        "seed": args.seed, "audit": args.audit, "device": args.device, "amp": args.amp,
        "simulations": args.simulations, "determinization_pool": 4, "opponent_simulations": args.opponent_simulations,
        "weights_sha256": digest(args.weights), "checkpoint_sha256": digest(args.checkpoint), "turn_limit": DONE,
        "batch_pairs": args.batch_pairs, "threads": args.threads,
    }
    with opponent_runtime(args) as (runtime, backend):
        metadata["opponent_backend"] = backend
        metadata["opponent_search"] = {"algorithm": "PUCT", "depth": 64, "world_pool": 3,
                                       "cpuct": 0.4, "dynamic_fpu": True,
                                       "fpu_reduction": 0.02965}
        if args.torch_weights:
            metadata["opponent_torch_weights_sha256"] = digest(args.torch_weights)
            metadata["service_batch"] = args.service_batch
            metadata["service_delay_ms"] = args.service_delay_ms
        with Popen([str(args.worker.resolve()), str(runtime.resolve()), str(args.opponent_simulations), str(args.threads)],
                   stdin=PIPE, stdout=PIPE, text=True, encoding="utf-8") as process:
            try:
                worker = Worker(process)
                bridge = Bridge(catalog, worker.ask(op="catalog"))
                while pairs := list(islice(schedule, args.batch_pairs)):
                    result = run_batch(worker, bridge, engine, [item for pair in pairs for item in pair],
                                       audit=args.audit, probe=args.probe)
                    if args.probe:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        args.output.write_text(json.dumps({**metadata, **result}, indent=2), encoding="utf-8")
                        return
                    batch, count = result
                    games.extend(batch)
                    checks += count
                    save_result(args.output, {**metadata, "audited_decisions": checks}, games)
                    print(f"SplendoRust: {len(games)} / {2 * args.pairs} games", flush=True)
            finally:
                process.stdin.close()
                if process.wait(timeout=30) and sys.exc_info()[0] is None:
                    raise RuntimeError("SplendoRust worker failed")


if __name__ == "__main__":
    main()
