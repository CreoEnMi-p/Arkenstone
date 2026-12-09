"""Paired Phase 1 games refereed by alpha-zero-general's native SplendorGame."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import islice
from math import log
from multiprocessing import get_context
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from engine import Action, ActorObservation, Catalog, LegalMask, Phase, Rules
from engine.actions import TAKE_SETS
from engine.state import PlayerObservation, ReserveObservation
from eval.phase1_external import Arkenstone, digest, paired_schedule, save_result
from eval.splendor_ref_arena import card_signature, noble_signature
from eval.splendor_zero_adapter import _match_catalog

DECK_COUNTS = slice(25, 31, 2)
DECK_BITS = slice(26, 31, 2)
NOBLES = slice(31, 34)
PLAYER_TOKENS = slice(34, 36)
PLAYER_CARDS = slice(42, 44)
RESERVES = 44
TAKE, RETURN, PASS = 30, 60, 80
TURN_LIMIT = 124


def bits(actions):
    return LegalMask(sum(1 << int(action) for action in set(actions)))


def card_at(row, tier):
    cost, gain = row
    return tier, int(np.argmax(gain[:5])), int(gain[6]), tuple(map(int, cost[:5]))


def noble_at(row):
    return int(row[6]), tuple(map(int, row[:5]))


@dataclass(frozen=True, slots=True)
class World:
    board: np.ndarray
    actor: int
    turn: int
    # The native board stores discounts and reserve descriptors. Keep purchase
    # identities and reserve provenance for Arkenstone's entity features.
    bought: tuple = ((), ())
    held: tuple = ((), ())


class Bridge:
    def __init__(self, catalog, game, logic):
        self.catalog = catalog
        self.game = game
        self.tables = (logic.np_all_cards_1, logic.np_all_cards_2, logic.np_all_cards_3)
        self.native_cards = tuple(
            card_at(row, tier + 1) for tier, table in enumerate(self.tables) for color in table for row in color
        )
        self.cards = dict(zip(self.native_cards, _match_catalog(
            [(card_signature(c), c) for c in catalog.cards], self.native_cards, "card",
        ), strict=True))
        native_nobles = [noble_at(row) for row in logic.np_all_nobles]
        self.nobles = dict(zip(native_nobles, _match_catalog(
            [(noble_signature(n), n) for n in catalog.nobles], native_nobles, "noble",
        ), strict=True))
        main = (*range(Action.BUY_MARKET, Action.BUY_RESERVED),
                *range(Action.RESERVE_MARKET, Action.PASS),
                *range(Action.BUY_RESERVED, Action.RESERVE_MARKET),
                *(TAKE_SETS.index(tuple(np.flatnonzero(row[:5]))) for row in logic.np_different_gems_up_to_3),
                *range(Action.TAKE_DOUBLE, Action.BUY_MARKET))
        self.main = (*main, *([None] * (PASS - len(main))), Action.PASS)
        returns = [tuple(np.flatnonzero(row[:5])) for row in logic.np_different_gems_up_to_2]
        returns.extend((color, color) for color in range(5))
        self.returns = dict(zip(range(RETURN, PASS), returns, strict=True))
        self.indices = {
            self.cards[card_at(row, tier + 1)].id: (tier, color, index)
            for tier, table in enumerate(self.tables) for color, stack in enumerate(table)
            for index, row in enumerate(stack)
        }

    def market_card(self, board, slot):
        row = board[1+2*slot:3+2*slot]
        return self.cards[card_at(row, 1 + slot // 4)] if row[0, :5].any() else None

    def reserve_card(self, board, seat, slot, tier):
        start = RESERVES + 6 * seat + 2 * slot
        return self.cards[card_at(board[start:start+2], tier)]

    def advance(self, world, move, draw_seed):
        board, actor = self.game.getNextState(world.board, world.actor, move, draw_seed)
        if actor != world.actor ^ 1:
            raise ValueError("unexpected player after a native AlphaZero move")
        bought, held = list(world.bought), list(world.held)
        seat = world.actor
        if move < 12:
            bought[seat] += (self.market_card(world.board, move),)
        elif move < 24:
            held[seat] += ((1 + (move - 12) // 4, False),)
        elif move < 27:
            held[seat] += ((move - 23, True),)
        elif move < TAKE:
            slot = move - 27
            bought[seat] += (self.reserve_card(world.board, seat, slot, held[seat][slot][0]),)
            held[seat] = held[seat][:slot] + held[seat][slot+1:]
        return World(board, actor, world.turn + 1, tuple(bought), tuple(held))

    def view(self, world, viewer=None):
        board, actor = world.board, world.actor
        viewer = actor if viewer is None else viewer
        players = []
        for seat, (tokens, cards, owned, held) in enumerate(
            zip(board[PLAYER_TOKENS], board[PLAYER_CARDS], world.bought, world.held, strict=True)
        ):
            reserves = tuple(ReserveObservation(tier, self.reserve_card(board, seat, i, tier)
                                                if seat == viewer or not hidden else None, hidden)
                             for i, (tier, hidden) in enumerate(held))
            nobles = tuple(self.nobles[noble_at(row)] for row in board[36+3*seat:39+3*seat] if row[6])
            players.append(PlayerObservation(tuple(map(int, tokens[:6])), tuple(map(int, cards[:5])), owned,
                                             reserves, nobles, int(cards[6]) + sum(n.points for n in nobles)))
        return ActorObservation(
            self.catalog, Rules(), viewer, actor, 0, world.turn, Phase.MAIN_ACTION,
            tuple(self.market_card(board, slot) for slot in range(12)),
            tuple(map(int, board[DECK_COUNTS, :5].sum(axis=1))),
            tuple(self.nobles[noble_at(row)] if row[6] else None for row in board[NOBLES]),
            tuple(map(int, board[0, :6])), tuple(players), None, 0, None,
        )

    def sample_world(self, world, obs, rng):
        """Pool unseen cards by tier and resample blind reserves plus deck together."""
        board = world.board.copy()
        visible = {card.id for card in obs.market if card is not None}
        for player in obs.players:
            visible.update(card.id for card in player.purchased)
            visible.update(r.card.id for r in player.reserves if r.card is not None)
        deck = [[] for _ in self.tables]
        for card in self.catalog.cards:
            if card.id not in visible:
                deck[card.level - 1].append(card)
        for tier in deck:
            rng.shuffle(tier)
        enemy = 1 - obs.viewer
        for slot, reserve in enumerate(obs.players[enemy].reserves):
            if reserve.card is None:
                card = deck[reserve.level - 1].pop()
                tier, color, index = self.indices[card.id]
                start = RESERVES + 6 * enemy + 2 * slot
                board[start:start+2] = self.tables[tier][color][index]
        if tuple(map(len, deck)) != obs.deck_sizes:
            raise ValueError("native deck partition does not match the public observation")
        board[DECK_BITS, :5] = 0
        board[DECK_COUNTS, :5] = 0
        bitfield = board[DECK_BITS, :5].view(np.uint8)
        for stack in deck:
            for card in stack:
                tier, color, index = self.indices[card.id]
                bitfield[tier, color] |= 128 >> index
                board[25 + 2*tier, color] += 1
        return replace(world, board=board)


class AwaySearch:
    """Use Arkenstone's Gumbel allocator and backup with native AlphaZero transitions."""

    def __init__(self, engine, bridge):
        from agents.neural import NeuralAgent
        from nn.native_inference import NativeEvaluator

        self.engine = engine
        self.bridge = bridge
        self.scorer = NativeEvaluator(NeuralAgent(engine.model, amp=engine.amp))

    def evaluate(self, positions):
        from search.gumbel import _softmax

        entries, mapping = [], []
        for view, legal in positions:
            main = {i: self.bridge.main[i] for i in legal if i < RETURN or i == PASS}
            hand = sum(view.players[view.active_player].tokens)
            returned = ({i: self.bridge.returns[i] for i in legal if RETURN <= i < PASS}
                        if hand >= 10 or not main else {})
            main_idx = discard_idx = None
            if main:
                main_idx = len(entries)
                entries.append((view, bits(main.values())))
            if returned:
                discard_idx = len(entries)
                entries.append((replace(view, phase=Phase.DISCARD_GEMS),
                                bits(Action.DISCARD + c for colors in returned.values() for c in colors)))
            if main_idx is None and discard_idx is None:
                raise ValueError("nonterminal AlphaZero position has no policy action")
            mapping.append((main, returned, main_idx, discard_idx))
        if not entries:
            return []
        backend = self.engine.backend
        config = self.engine.model.config
        tok, mask = backend.encode([backend.pack(view) for view, _ in entries], [mask for _, mask in entries],
                                   config.physics_enabled, color_entities=config.color_entities)
        logits, values = (output.tolist() for output in self.scorer.predict(tok, mask))
        result = []
        for main, returned, main_idx, discard_idx in mapping:
            priors = {i: logits[main_idx][action] for i, action in main.items()}
            # Aggregate the discard head's raw logits. Scaling its maximum
            # to the main head would give every return an artificial bonus.
            for i, colors in returned.items():
                priors[i] = sum(logits[discard_idx][Action.DISCARD + c] for c in colors) / len(colors)
            value_idx = main_idx if main_idx is not None else discard_idx
            result.append((_softmax(priors), float(values[value_idx])))
        return result

    def choose(self, positions):
        from search.gumbel import SearchRequest, _Edge, _Node, _Path, _Root, _value

        game = self.bridge.game
        views = [self.bridge.view(world) for world, _, _ in positions]
        scores = self.evaluate([(view, legal) for view, (_, legal, _) in zip(views, positions, strict=True)])
        roots = []
        for view, (world, _, rng), (dist, value) in zip(views, positions, scores, strict=True):
            priors = tuple(dist.get(i, 0.0) for i in range(PASS + 1))
            req = SearchRequest(view, bits(dist), SimpleNamespace(probabilities=priors, value=value),
                                rng, self.engine.search)
            root = _Root(req)
            pool = [(self.bridge.sample_world(world, view, rng), rng.randrange(1, 2**31))
                    for _ in range(req.config.determinization_pool)]
            roots.append((root, root.waves(), pool))

        live = roots
        while live:
            following, pending, frontier = [], [], {}
            for root, schedule, pool in live:
                wave = next(schedule, None)
                if wave is None:
                    continue
                following.append((root, schedule, pool))
                for action in wave:
                    edge = root.edges[action]
                    world, seed = pool[(edge.visits + edge.pending) % len(pool)]
                    path, history = [], root.history
                    while True:
                        edge.pending += 1
                        path.append((world.actor, edge))
                        world = self.bridge.advance(world, action, seed)
                        outcome = game.getGameEnded(world.board, world.actor)
                        if np.any(outcome):
                            credit = outcome[root.request.observation.viewer]
                            pending.append(_Path(path, root.request.observation.viewer, None,
                                                 0.0 if 0 < credit < 1 else float(credit)))
                            break
                        view = self.bridge.view(world)
                        # Same information-set history as normal Gumbel search.
                        history = history.advance(action, view)
                        if view not in history.nodes:
                            child = history.nodes[view] = _Node()
                            frontier[child] = (view, tuple(np.flatnonzero(game.getValidMoves(world.board, world.actor))))
                        else:
                            child = history.nodes[view]
                        if not child.edges:
                            pending.append(_Path(path, world.actor, child))
                            break
                        action = child.select(root.request.config)
                        edge = child.edges[action]
            for child, (dist, value) in zip(frontier, self.evaluate(list(frontier.values())), strict=True):
                child.edges = {a: _Edge(prior=p) for a, p in dist.items()}
                child.logits = {a: log(max(p, 1e-30)) for a, p in dist.items()}
                child.value = _value(value)
            for path in pending:
                path.backup()
            live = following
        return [root.winner for root, _, _ in roots]


def check_state(bridge, world, legal):
    view = bridge.view(world)
    if int(world.board[0, 6]) != world.turn:
        raise ValueError("native turn counter disagrees")
    actual = [p.score for p in view.players]
    if actual != [int(bridge.game.getScore(world.board, p)) for p in (0, 1)]:
        raise ValueError("native scores disagree")
    if tuple(b + sum(p.tokens[i] for p in view.players) for i, b in enumerate(view.bank)) != Rules().initial_bank:
        raise ValueError("native token supply changed")
    for seat, player in enumerate(view.players):
        authority = world.board[PLAYER_CARDS][seat]
        if set(i for i, v in enumerate(legal) if v and RETURN <= i < PASS) != {
            i for i, colors in bridge.returns.items()
            if all(colors.count(c) <= player.tokens[c] for c in colors)
        } and seat == view.viewer:
            raise ValueError("native standalone return mask differs")
        if (tuple(sum(c.color == i for c in player.purchased) for i in range(5)), sum(c.points for c in player.purchased)
            ) != (player.bonuses, int(authority[6])):
            raise ValueError("native purchases disagree with the action history")
    bridge.sample_world(world, view, Random(world.turn))


def play(bridge, search, opponent, specs, initialize, audit):
    worlds = [World(initialize(bridge.game.board, seed & 0xffffffff), 0, 0) for seed, _, _ in specs]
    if any(not np.array_equal(a.board, b.board) for a, b in zip(worlds[::2], worlds[1::2], strict=True)):
        raise ValueError("swapped seats did not receive the same initial board")
    rngs = [Random(seed) for _, seed, _ in specs]
    draws = [Random(seed ^ 0x93E3723A) for seed, _, _ in specs]
    opponent.reset([seed for _, seed, _ in specs])
    timings = [[0.0, 0.0] for _ in specs]
    returns = [[0, 0] for _ in specs]
    voluntary_returns = [[0, 0] for _ in specs]
    alive = list(range(len(specs)))
    checks = 0
    while alive:
        indices, positions, chosen, enemies = [], [], {}, {}
        for i in alive:
            world, (_, _, seat) = worlds[i], specs[i]
            legal = bridge.game.getValidMoves(world.board, world.actor)
            if audit:
                check_state(bridge, world, legal)
                checks += 1
            if world.actor == seat:
                indices.append(i)
                positions.append((world, tuple(np.flatnonzero(legal)), rngs[i]))
            else:
                enemies[i] = (world.board, world.actor, legal)
        opponent.submit(enemies)
        start = perf_counter()
        own = search.choose(positions) if positions else []
        elapsed = perf_counter() - start
        for i, action, (_, legal, _) in zip(indices, own, positions, strict=True):
            if action not in legal:
                raise ValueError(f"Arkenstone selected illegal native action {action}")
            chosen[i] = action
            timings[i][worlds[i].actor] += elapsed
        for i, action, seconds in opponent.receive():
            _, actor, legal = enemies[i]
            if not legal[action]:
                raise ValueError(f"AlphaZero selected illegal action {action}")
            chosen[i] = action
            timings[i][actor] += seconds
        for i in alive:
            world, move = worlds[i], chosen[i]
            if RETURN <= move < PASS:
                returns[i][world.actor] += 1
                hand = int(world.board[PLAYER_TOKENS][world.actor, :6].sum())
                if hand <= 9:
                    voluntary_returns[i][world.actor] += 1
                    if world.actor == specs[i][2]:
                        legal = bridge.game.getValidMoves(world.board, world.actor)
                        if legal[:RETURN].any() or legal[PASS]:
                            raise ValueError("Arkenstone voluntarily returned gems below the hand limit")
            worlds[i] = bridge.advance(world, move, draws[i].randrange(1, 2**31))
        alive = [i for i in alive if not np.any(bridge.game.getGameEnded(worlds[i].board, worlds[i].actor))]
        if any(worlds[i].turn >= TURN_LIMIT for i in alive):
            raise ValueError("native AlphaZero referee exceeded its turn cap")
    games = []
    for world, (seed, _, seat), timing, returned, voluntary in zip(
        worlds, specs, timings, returns, voluntary_returns, strict=True,
    ):
        result = bridge.game.getGameEnded(world.board, world.actor)[seat]
        scores = [int(bridge.game.getScore(world.board, i)) for i in (0, 1)]
        games.append({"board_seed": seed, "contender_seat": seat, "scores": scores, "turns": world.turn,
                      "outcome": "wins" if result == 1 else "losses" if result == -1 else "draws",
                      "reason": "native_turn_limit" if max(scores) < 15 else "score", "score_diff": scores[seat]-scores[1-seat],
                      "policy_seconds_by_seat": timing, "returns_by_seat": returned,
                      "returns_below_limit_by_seat": voluntary})
    return games, checks


def attach_onnx(net, game, output):
    # Upstream's exporter predates the PyTorch default switch to Dynamo.
    # The original tracer supports its adaptive max pool and preserves the network.
    import onnxruntime as ort
    import torch

    net.nnet.cpu().eval()
    board = game.getInitBoard()
    legal = game.getValidMoves(board, 0)
    inputs = (torch.from_numpy(board.astype(np.float32))[None, :], torch.from_numpy(legal)[None, :])
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net.nnet, inputs, str(output), input_names=["board", "valid_actions"],
                      output_names=["pi", "v"], opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    net.ort_session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = net.nnet(*inputs)
    actual = net.ort_session.run(None, dict(zip(("board", "valid_actions"), (x.numpy() for x in inputs))))
    for reference, converted in zip(expected, actual, strict=True):
        np.testing.assert_allclose(converted, reference.numpy(), atol=2e-5, rtol=2e-5)
    net.current_mode = "onnx"



def mcts_worker(pipe, checkout, exported, args):
    sys.path.insert(0, str(checkout))
    import onnxruntime as ort
    from MCTS import MCTS
    from splendor.SplendorGame import SplendorGame
    from utils import dotdict

    class Net:
        def predict(self, board, legal):
            pi, value = session.run(None, {"board": board.astype(np.float32)[None, :],
                                           "valid_actions": np.asarray(legal, dtype=np.bool_)[None, :]})
            return np.exp(pi[0]), value[0]

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(exported), sess_options=options, providers=["CPUExecutionProvider"])
    game, net = SplendorGame(), Net()
    pipe.send(True)
    while (request := pipe.recv()) is not None:
        op, rows = request
        if op == "reset":
            seeds = dict(rows)
            rivals = {index: MCTS(game, net, dotdict(args)) for index in seeds}
            for index, seed in rows:
                rivals[index].rng = np.random.default_rng(seed)
            continue
        result = []
        for index, board, actor in rows:
            start = perf_counter()
            np.random.seed((seeds[index] ^ int(board[0, 6])) & 0xffffffff)
            canonical = game.getCanonicalForm(board, actor)
            probs = rivals[index].getActionProb(canonical, temp=0, force_full_search=True)[0]
            result.append((index, int(np.argmax(probs)), perf_counter() - start))
        pipe.send(result)


class Opponents:
    def __init__(self, pipes):
        self.pipes = pipes

    def reset(self, seeds):
        for worker, pipe in enumerate(self.pipes):
            pipe.send(("reset", list(enumerate(seeds))[worker::len(self.pipes)]))

    def submit(self, enemies):
        for worker, pipe in enumerate(self.pipes):
            pipe.send(("choose", [(i, board, actor) for i, (board, actor, _) in enemies.items()
                                  if i % len(self.pipes) == worker]))

    def receive(self):
        for pipe in self.pipes:
            yield from pipe.recv()


@contextmanager
def run_opponents(workers, checkout, exported, args):
    context = get_context("spawn")
    pipes, processes = [], []
    try:
        for _ in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=mcts_worker, args=(child, checkout, exported, args))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        for pipe in pipes:
            if pipe.recv() is not True:
                raise RuntimeError("native AlphaZero worker failed to initialize")
        yield Opponents(pipes)
    finally:
        for pipe, process in zip(pipes, processes, strict=True):
            if process.is_alive():
                try:
                    pipe.send(None)
                except BrokenPipeError:
                    pass
        for pipe, process in zip(pipes, processes, strict=True):
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
            pipe.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "checkpoint", "cards", "nobles", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=40122201)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--opponent-simulations", type=int, default=256)
    parser.add_argument("--opponent-workers", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if min(args.pairs, args.batch_pairs, args.simulations, args.opponent_simulations, args.opponent_workers) < 1:
        parser.error("expected positive counts")

    from numba import njit
    sys.path.insert(0, str(args.repo.resolve()))
    from splendor import SplendorLogic
    from splendor.NNet import NNetWrapper
    from splendor.SplendorGame import SplendorGame

    @njit
    def initialize(board, seed):
        np.random.seed(seed)
        board.init_game()
        return board.get_state().copy()

    from torch import load

    catalog = Catalog.load(args.cards, args.nobles)
    engine = Arkenstone(catalog, args.checkpoint, args.device, args.amp, args.simulations)
    bridge = Bridge(catalog, SplendorGame(), SplendorLogic)
    search = AwaySearch(engine, bridge)
    weights = args.repo / "splendor" / "pretrained_2players.pt"
    payload = load(weights, map_location="cpu", weights_only=True)
    net = NNetWrapper(bridge.game, payload["nn_args"])
    net.load_checkpoint(str(weights.parent), weights.name)
    exported = args.output.with_suffix(".onnx").resolve()
    attach_onnx(net, bridge.game, exported)
    source = payload["args"]
    args_mcts = {"numMCTSSims": args.opponent_simulations, "cpuct": source["cpuct"],
                 "fpu": source["fpu"], "fpu_root": source.get("fpu_root", source["fpu"]),
                 "universes": source["universes"], "prob_fullMCTS": 1., "forced_playouts": False,
                 "forced_playouts_k": 1.5, "no_mem_optim": False}

    metadata = {"rules": "alpha-zero-general native two-player", "seed": args.seed, "device": args.device,
                "amp": args.amp, "audit": args.audit, "simulations": args.simulations, "determinization_pool": 4,
                "opponent_simulations": args.opponent_simulations, "opponent_backend": "ONNX Runtime CPUExecutionProvider",
                "opponent_temperature": 0, "opponent_universes": source["universes"],
                "opponent_workers": args.opponent_workers, "batch_pairs": args.batch_pairs,
                "opponent_reuses_tree_across_turns": True, "return_hand_threshold": 10,
                "weights_sha256": digest(weights), "checkpoint_sha256": digest(args.checkpoint)}
    schedule = paired_schedule(args.seed, args.pairs)
    games, checks = [], 0
    with run_opponents(args.opponent_workers, args.repo.resolve(), exported, args_mcts) as opponent:
        while pairs := list(islice(schedule, args.batch_pairs)):
            batch, count = play(bridge, search, opponent, [item for pair in pairs for item in pair], initialize, args.audit)
            games.extend(batch)
            checks += count
            save_result(args.output, {**metadata, "audited_turns": checks}, games)
            print(f"alpha-zero-general: {len(games)} / {2 * args.pairs} games", flush=True)


if __name__ == "__main__":
    main()
