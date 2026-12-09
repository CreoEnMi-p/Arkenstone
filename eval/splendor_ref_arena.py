"""Run persistent Python policies against the unmodified Splendor-Ref referee."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import shutil
from subprocess import DEVNULL, PIPE, Popen
from tempfile import TemporaryDirectory
from time import perf_counter

from agents import GreedyAgent, RandomAgent
from engine import Action, ActorObservation, Catalog, Phase, Rules, WorldState
from engine.actions import MARKET_WIDTH, TAKE_SETS
from engine.catalog import COLORS, LEVELS
from engine.state import PlayerObservation, ReserveObservation
from eval.phase1_benchmark import summarize_pairs
from eval.splendor_zero_adapter import _match_catalog

TOKENS = (*COLORS, "joker")
DECK_IDS = dict(zip(LEVELS, (91, 92, 93), strict=True))
FACE_UP = tuple(f"level{level}" for level in LEVELS)
DECK_SIZES = tuple(f"deck_level{level}_size" for level in LEVELS)


def card_signature(card):
    return card.level, card.color, card.points, card.cost


def noble_signature(noble):
    return noble.points, noble.requirements


class RefCatalog:
    def __init__(self, local, referee):
        local.validate_standard_counts()
        referee.validate_standard_counts()
        self.local = local
        self.cards = self._by_id(local.cards, referee.cards, card_signature, "card")
        self.nobles = self._by_id(local.nobles, referee.nobles, noble_signature, "noble")
        self.card_ids = {local_card.id: ref_id for ref_id, local_card in self.cards.items()}
        self.noble_ids = {local_noble.id: ref_id for ref_id, local_noble in self.nobles.items()}

    @staticmethod
    def _by_id(local, remote, signature, kind):
        matched = _match_catalog([(signature(row), row) for row in local],
                                 [signature(row) for row in remote], kind)
        return dict(zip((row.id for row in remote), matched, strict=True))

    @classmethod
    def load(cls, cards, nobles, referee):
        return cls(Catalog.load(cards, nobles), Catalog.load(referee / "cards.json", referee / "nobles.json"))


def token_counts(values, names=TOKENS):
    return tuple(values[name] for name in names)


class RefTable:
    """Recover visible reserves from public moves; blind IDs stay private."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.reserves = [[], []]
        self.passes = 0

    def observation(self, frame, *, omniscient=False):
        viewer = frame.get("you", frame["active_player_id"]) - 1
        board = frame["board"]
        market = tuple(self.catalog.cards[card] if card else None
                       for tier in FACE_UP for card in board["face_up_cards"][tier])
        if len(market) != MARKET_WIDTH * len(LEVELS):
            raise ValueError("unexpected Splendor-Ref market width")
        players = []
        for seat, player in enumerate(frame["players"]):
            reserves = []
            for wire_id, public_id in zip(player["reserved_card_ids"], self.reserves[seat], strict=True):
                blind = public_id in DECK_IDS.values()
                if seat == viewer or omniscient:
                    card = self.catalog.cards[wire_id]
                    if (DECK_IDS[card.level] if blind else wire_id) != public_id:
                        raise ValueError("Splendor-Ref reserve disagrees with the move history")
                else:
                    card = None if blind else self.catalog.cards[public_id]
                    if wire_id != (public_id if blind else DECK_IDS[card.level]):
                        raise ValueError("unexpected Splendor-Ref reserve mask")
                reserves.append(ReserveObservation(wire_id - 90 if card is None else card.level, card, blind))
            players.append(PlayerObservation(
                token_counts(player["gems"]), token_counts(player["discounts"], COLORS),
                tuple(self.catalog.cards[c] for c in player["purchased_card_ids"]), tuple(reserves),
                tuple(self.catalog.nobles[n] for n in player["owned_noble_ids"]), player["points"],
            ))
        return ActorObservation(
            self.catalog.local, Rules(), viewer, frame["active_player_id"] - 1, 0, frame["move"] - 1,
            Phase.MAIN_ACTION, market, tuple(board[key] for key in DECK_SIZES),
            tuple(self.catalog.nobles[n] for n in board["nobles"]),
            token_counts(board["gems"]), tuple(players), None, self.passes, None,
        )

    def record(self, frame, command):
        seat = frame["active_player_id"] - 1
        words = command.split()
        if words[0] == "RESERVE":
            self.reserves[seat].append(int(words[1]))
        if words[0] == "BUY" and int(words[1]) in frame["players"][seat]["reserved_card_ids"]:
            slot = frame["players"][seat]["reserved_card_ids"].index(int(words[1]))
            self.reserves[seat].pop(slot)
        self.passes = self.passes + 1 if words[0] == "PASS" else 0


def main_command(obs, action, catalog):
    if action < Action.TAKE_DOUBLE:
        return ["TAKE", *(TOKENS[i] for i in TAKE_SETS[action])]
    if action < Action.BUY_MARKET:
        return ["TAKE", *([TOKENS[action - Action.TAKE_DOUBLE]] * 2)]
    if action < Action.BUY_RESERVED:
        return ["BUY", str(catalog.card_ids[obs.market[action - Action.BUY_MARKET].id])]
    if action < Action.RESERVE_MARKET:
        card = obs.players[obs.viewer].reserves[action - Action.BUY_RESERVED].card
        return ["BUY", str(catalog.card_ids[card.id])]
    if action < Action.RESERVE_DECK:
        return ["RESERVE", str(catalog.card_ids[obs.market[action - Action.RESERVE_MARKET].id])]
    if action < Action.PASS:
        return ["RESERVE", str(DECK_IDS[LEVELS[action - Action.RESERVE_DECK]])]
    if action == Action.PASS:
        return ["PASS"]
    raise ValueError(f"not a main action: {action}")


def advance(world, action, *, buying):
    # Splendor-Ref awards a noble on BUY only. Keep the board visible to the policy
    # between discards and suppress the local automatic award during non-BUY steps.
    if buying:
        world.step(action)
    else:
        nobles = world.nobles
        world.nobles = []
        try:
            world.step(action)
        finally:
            world.nobles = nobles


@dataclass
class RefDecision:
    command: str
    actions: tuple[int, ...]
    legal_main: frozenset[tuple[str, ...]]


def choose_turn(obs, catalog, policy, rng):
    world = WorldState.sample(obs, rng)
    options = world.legal_mask()
    legal_main = frozenset(tuple(main_command(obs, action, catalog)) for action in options.actions())
    actions = []

    def decide(view, mask):
        action = int(policy.select_action(view, mask))
        if not mask[action]:
            raise ValueError(f"illegal local action {action} in {view.phase.value}")
        actions.append(action)
        return action

    first = decide(obs, options)
    words = main_command(obs, first, catalog)
    buying = words[0] == "BUY"
    player = world.players[obs.viewer]
    before = player.tokens.copy()
    advance(world, first, buying=buying)
    discarded = []
    while world.turn == obs.turn:
        phase = world.phase
        action = decide(world.get_observation(obs.viewer), world.legal_mask())
        if phase is Phase.DISCARD_GEMS:
            discarded.append(TOKENS[action - Action.DISCARD])
        advance(world, action, buying=buying)
    if buying:
        words.extend(("USING", *(color for color, available, left in zip(TOKENS, before, player.tokens, strict=True)
                                  for _ in range(available - left))))
        if len(player.nobles) > len(obs.players[obs.viewer].nobles):
            words.extend(("NOBLE", str(catalog.noble_ids[player.nobles[-1].id])))
    if discarded:
        words.extend(("RETURN", *discarded))
    return RefDecision(" ".join(words), tuple(actions), legal_main)


@contextmanager
def referee_process(executable, cwd, seed):
    with Popen([str(executable), str(seed)], cwd=cwd, stdin=PIPE, stdout=PIPE,
               stderr=DEVNULL, text=True, encoding="utf-8") as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def state_log(path):
    return [json.loads(line.split(": ", 1)[1]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith(("Initial State: ", "Post-Move State: "))]


def play_game(executable, ref_dir, catalog, seed, seat, policies, *, limit=400, audit=None):
    if not 1 <= seed < 2**31 or seat not in (0, 1) or limit <= 0:
        raise ValueError("expected a positive signed 32-bit seed, seat 0 or 1 and a positive turn limit")
    table = RefTable(catalog)
    policies = policies if seat == 0 else policies[::-1]
    rngs = [Random((seed << 1) + role) for role in (seat, seat ^ 1)]
    elapsed = [0.0, 0.0]
    turns = [0, 0]
    decisions = []
    with TemporaryDirectory(prefix="arkenstone-ref-") as tmp:
        cwd = Path(tmp)
        for name in ("cards.json", "nobles.json"):
            shutil.copyfile(ref_dir / name, cwd / name)
        with referee_process(executable, cwd, seed) as process:
            line = process.stdout.readline()
            while line.startswith("{"):
                frames = [json.loads(line), json.loads(process.stdout.readline())]
                actor = (len(decisions) % 2)
                if [(f["you"], f["active_player_id"], f["move"]) for f in frames] != [
                    (1, actor + 1, len(decisions) + 1), (2, actor + 1, len(decisions) + 1)
                ]:
                    raise RuntimeError("unexpected Splendor-Ref view, player or move number")
                frame = frames[actor]
                if len(decisions) == limit:
                    if audit is not None:
                        raise RuntimeError(f"seed {seed} exceeded the gate's {limit}-turn limit")
                    scores = [p["points"] for p in frame["players"]]
                    outcome, reason = "deadlocks", "turn_limit"
                    break
                start = perf_counter()
                view = table.observation(frame)
                decision = choose_turn(view, catalog, policies[actor], rngs[actor])
                elapsed[actor] += perf_counter() - start
                table.record(frame, decision.command)
                decisions.append(decision)
                turns[actor] += 1
                process.stdin.write(decision.command + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
            else:
                result = line.strip()
                extra = process.stdout.read().splitlines()
                if process.wait() != 0 or extra != [f"SEED: {seed}"]:
                    raise RuntimeError(f"seed {seed}, turn {len(decisions)}: referee failed: {result} {extra}")
                snapshots = state_log(cwd / "game.log")
                if len(snapshots) != len(decisions) + 1:
                    raise RuntimeError("Splendor-Ref log is missing accepted moves")
                if audit is not None:
                    audit(cwd, seed, snapshots, decisions)
                scores = [p["points"] for p in snapshots[-1]["players"]]
                if result == "RESULT: TIE":
                    outcome = "deadlocks" if table.passes == 2 else "draws"
                    reason = "consecutive_passes" if table.passes == 2 else "score_tie"
                elif result in ("WINNER: Player 1", "WINNER: Player 2"):
                    outcome = "wins" if int(result[-1]) - 1 == seat else "losses"
                    reason = "score"
                else:
                    raise RuntimeError(f"unexpected Splendor-Ref result: {result}")
    return {"board_seed": seed, "contender_seat": seat, "outcome": outcome, "reason": reason, "scores": scores,
            "score_diff": scores[seat] - scores[1 - seat], "turns": sum(turns), "policy_seconds_by_seat": elapsed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("referee", "ref-data", "cards", "nobles", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=40090)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, help="Run the frozen Arkenstone configuration against Greedy")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if not 1 <= args.seed < args.seed + args.pairs <= 2**31:
        parser.error("expected positive pairs and signed 32-bit referee seeds")
    catalog = RefCatalog.load(args.cards, args.nobles, args.ref_data)
    if args.checkpoint:
        import torch

        from agents.hybrid import HybridAgent
        from agents.neural import NeuralAgent
        from engine.native import NativeBackend, load_native
        from eval.batch import choose_batch
        from nn.checkpoints import load_checkpoint
        from search.gumbel import SearchConfig

        torch.set_num_threads(1)
        model, _ = load_checkpoint(args.checkpoint, args.device)
        backend = NativeBackend(load_native("rust", color_entities=model.config.color_entities), catalog.local)
        search = SearchConfig(64, determinization_pool=4)
        evaluators, telemetry = {}, Counter()

        class NativePolicy:
            def __init__(self, seed):
                self.agent = HybridAgent(NeuralAgent(model), seed=seed, mode="always", endgame=False, search=search)

            def select_action(self, view, legal):
                cases = [(self.agent, view, legal, backend.pack(view))]
                return choose_batch(cases, backend, telemetry, evaluators)[0]

        def policies(seed):
            return NativePolicy(seed), GreedyAgent()

        labels = [args.checkpoint.name, "Greedy"]
    else:
        def policies(seed):
            return GreedyAgent(), RandomAgent(seed)

        labels = ["Greedy", "Random"]

    games = [
        play_game(args.referee.resolve(), args.ref_data, catalog, seed, seat, policies(seed))
        for seed in range(args.seed, args.seed + args.pairs) for seat in (0, 1)
    ]
    times = {role: sum(g["policy_seconds_by_seat"][g["contender_seat"] ^ side] for g in games)
             / sum((g["turns"] + 1 - (g["contender_seat"] ^ side)) // 2 for g in games)
             for side, role in enumerate(("contender", "opponent"))}
    data = {"policies": labels, **summarize_pairs(games, times), "games": games}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
