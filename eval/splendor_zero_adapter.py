"""Run Arkenstone in Splendor-Zero's paired Arena under its V1 rules."""

import argparse
from dataclasses import replace
from importlib import import_module
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path
from random import Random
import sys

from engine import Action, ActorObservation, Catalog, LegalMask, Phase, Rules, WorldState
from engine.actions import MARKET_SLOTS, MAX_NOBLES, TAKE_SETS
from engine.catalog import COLORS
from engine.catalog_cli import add_catalog_args, load_catalog
from search.cli import add_search_tuning_args
from engine.state import PlayerObservation, ReserveObservation

# Splendor-Zero M1 observation and policy ABI.
OBS_SIZE = 494
ACTION_COUNT = 149
EMPTY = 255
V1_COLORS = ("white", "blue", "green", "red", "black")
PHASES = (Phase.MAIN_ACTION, Phase.DISCARD_GEMS, Phase.CHOOSE_NOBLE, Phase.TERMINAL)
DISCARD_START, NOBLE_START = 61, 144
V1_TAKES = tuple(colors for n in range(1, 4)
                 for colors in sorted(combinations(range(5), n), key=lambda colors: colors[::-1]))
V1_DISCARDS = tuple(tuple(colors.count(c) for c in range(6))
                    for n in range(1, 4) for colors in combinations_with_replacement(range(6), n))


def _match_catalog(local, external, kind):
    by_signature = dict(local)
    if (len(by_signature) != len(local) or len(set(external)) != len(external)
            or by_signature.keys() != set(external)):
        raise ValueError(f"{kind} catalogs must have identical, unique signatures")
    return tuple(by_signature[signature] for signature in external)


class ArenaAdapter:
    """Translate the public V1 wire format and run a local micro-step policy."""

    def __init__(self, catalog: Catalog, cards, nobles, policy):
        catalog.validate_standard_counts()
        self.catalog = catalog
        self.policy = policy
        self.rules = Rules(splendor_zero_v1=True)
        self.local_colors = tuple(V1_COLORS.index(color) for color in COLORS) + (5,)
        self.arena_colors = tuple(COLORS.index(color) for color in V1_COLORS) + (5,)
        self.cards = _match_catalog(
            [((c.level, c.color, c.points, c.cost), c) for c in catalog.cards],
            [(tier, self.arena_colors[bonus], points, self._local(cost)) for tier, bonus, points, cost in cards],
            "card",
        )
        self.nobles = _match_catalog(
            [((n.points, n.requirements), n) for n in catalog.nobles],
            [(points, self._local(cost)) for points, cost in nobles],
            "noble",
        )
        self.card_ids = {card.id: index for index, card in enumerate(self.cards)}
        self.noble_ids = {noble.id: index for index, noble in enumerate(self.nobles)}
        if len(self.card_ids) != len(self.cards) or len(self.noble_ids) != len(self.nobles):
            raise ValueError("Arkenstone card and noble IDs must be unique within their catalogs")
        take_actions = {tuple(sorted(self.arena_colors[i] for i in colors)): 30 + index
                        for index, colors in enumerate(V1_TAKES)}
        self.takes = {Action.TAKE_DISTINCT + index: take_actions[colors]
                      for index, colors in enumerate(TAKE_SETS)}
        self.takes.update({Action.TAKE_DOUBLE + c: 55 + self.local_colors[c] for c in range(5)})
        self.discards = {self._local(counts): DISCARD_START + index for index, counts in enumerate(V1_DISCARDS)}

    def _local(self, values):
        return tuple(values[c] for c in self.local_colors[:len(values)])

    def decode(self, observation) -> tuple[ActorObservation, tuple[int, ...]]:
        """Return the observation and the occupied V1 reserve slots of its actor."""
        row = bytes(observation)
        if len(row) != OBS_SIZE or row[0] != 2 or row[1] >= 2 or row[2] >= len(PHASES):
            raise ValueError("expected a two-player Splendor-Zero V1 observation")
        actor, phase = row[1], PHASES[row[2]]
        turn = int.from_bytes(row[4:8], "little")
        players = []
        actor_slots = ()
        for seat in range(2):
            base = 34 + 115 * seat
            player = row[base:base + 115]
            bought = tuple(card for owns, card in zip(player[13:103], self.cards, strict=True) if owns)
            claims = int.from_bytes(player[112:114], "little")
            owned_nobles = tuple(noble for i, noble in enumerate(self.nobles) if claims & (1 << i))
            reserves = []
            slots = []
            for slot, offset in enumerate(range(103, 112, 3)):
                card_id, tier, hidden = player[offset:offset + 3]
                if tier == 0:
                    continue
                visible = seat == actor or not hidden
                if visible and card_id >= len(self.cards):
                    raise ValueError("a visible reservation has no valid card ID")
                card = self.cards[card_id] if visible else None
                reserves.append(ReserveObservation(tier, card, bool(hidden)))
                slots.append(slot)
            if seat == actor:
                actor_slots = tuple(slots)
            players.append(PlayerObservation(self._local(player[:6]), self._local(player[6:11]), bought,
                                             tuple(reserves), owned_nobles, player[11]))
        winners = None
        if phase is Phase.TERMINAL:
            finish = [(player.score, -len(player.purchased)) for player in players]
            winners = () if finish[0] == finish[1] else (int(finish[1] > finish[0]),)
        obs = ActorObservation(
            self.catalog, self.rules, actor, actor, 0, turn, phase,
            tuple(None if value == EMPTY else self.cards[value] for value in row[22:34]),
            tuple(row[14:17]), tuple(None if value == EMPTY else self.nobles[value] for value in row[17:22]),
            self._local(row[8:14]), tuple(players), None, 0, winners,
        )
        return obs, actor_slots

    def _moves(self, phase, reserve_slots):
        if phase is Phase.MAIN_ACTION:
            return {
                **self.takes,
                **{Action.BUY_MARKET + i: i for i in range(MARKET_SLOTS)},
                **{Action.BUY_RESERVED + i: 12 + slot for i, slot in enumerate(reserve_slots)},
                **{Action.RESERVE_MARKET + i: 15 + i for i in range(MARKET_SLOTS)},
                **{Action.RESERVE_DECK + i: 27 + i for i in range(3)},
                Action.PASS: 60,
            }
        if phase is Phase.CHOOSE_NOBLE:
            return {Action.CHOOSE_NOBLE + i: NOBLE_START + i for i in range(MAX_NOBLES)}
        if phase is Phase.TERMINAL:
            return {}
        raise ValueError("multi-gem discards are translated as a sequence")

    def _discard(self, obs, rng):
        world = WorldState.sample(obs, rng)
        counts = [0] * 6
        while world.phase is Phase.DISCARD_GEMS:
            mask = world.legal_mask()
            action = int(self.policy(world.get_observation(obs.viewer), mask, rng))
            if not mask[action]:
                raise ValueError(f"Arkenstone returned illegal discard action {action}")
            counts[action - Action.DISCARD] += 1
            world.step(action)
        return self.discards[tuple(counts)]

    def __call__(self, observation, legal_mask, rng):
        obs, reserved = self.decode(observation)
        legal = {i for i, enabled in enumerate(legal_mask) if enabled}
        if (len(legal_mask) != ACTION_COUNT or not legal or obs.phase is Phase.TERMINAL):
            raise ValueError("expected a nonterminal Splendor-Zero V1 legal mask")
        # Arena owns independent NumPy RNG streams per game and seat.
        local_rng = Random(int.from_bytes(rng.bytes(8), "little"))
        if obs.phase is Phase.DISCARD_GEMS:
            action = self._discard(obs, local_rng)
        else:
            moves = {local: remote for local, remote in self._moves(obs.phase, reserved).items() if remote in legal}
            if len(moves) != len(legal):
                raise ValueError("unmapped legal Splendor-Zero action")
            mask = LegalMask(sum(1 << local for local in moves))
            local_action = int(self.policy(obs, mask, local_rng))
            if not mask[local_action]:
                raise ValueError(f"Arkenstone returned illegal action {local_action}")
            action = moves[local_action]
        if action not in legal:
            raise ValueError(f"Arkenstone translated to illegal Splendor-Zero action {action}")
        return action


def _load_arena(repo: Path):
    root = repo.resolve()
    if not (root / "splendor_zero" / "arena" / "agents.py").is_file():
        raise ValueError("point --splendor-zero at a checkout containing splendor_zero/arena/agents.py")
    sys.path.insert(0, str(root))
    package = import_module("splendor_zero")
    if root not in Path(package.__file__).resolve().parents:
        raise ValueError("Splendor-Zero is already loaded from a different checkout")
    engine = import_module("splendor_zero._engine")
    if (engine.OBS_SIZE, engine.ACTION_COUNT) != (OBS_SIZE, ACTION_COUNT):
        raise ValueError("unsupported Splendor-Zero observation or action ABI")
    return engine, import_module("splendor_zero.arena.agents")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    parser.add_argument("--splendor-zero", type=Path, required=True,
                        help="Local checkout with a built splendor_zero._engine extension")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--opponent", choices=("l1", "l2", "neural"), default="l1")
    parser.add_argument("--opponent-checkpoint", type=Path, help="Splendor-Zero model checkpoint for --opponent neural")
    parser.add_argument("--opponent-simulations", type=int, default=64)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4242, help="First of the consecutive board seeds")
    parser.add_argument("--rng-seed", type=int, default=7816, help="Arena policy RNG and cluster bootstrap seed")
    parser.add_argument("--simulations", type=int, default=16, help="Use 0 for direct policy inference")
    add_search_tuning_args(parser)
    parser.add_argument("--plan-prior-weight", type=float, default=0.0,
                        help="Deprecated static search-prior experiment")
    parser.add_argument("--limit", type=int, default=400, help="External Arena's cutoff in completed turns")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if (min(args.pairs, args.opponent_simulations, args.limit) < 1 or args.simulations < 0
            or args.rng_seed < 0 or not 0 <= args.seed < args.seed + args.pairs <= 2**64):
        parser.error("invalid pair, search, turn limit or seed configuration")
    if (args.opponent == "neural") != (args.opponent_checkpoint is not None):
        parser.error("--opponent neural requires --opponent-checkpoint, and L1/L2 do not use checkpoints")
    if args.simulations == 0 and (args.plan_prior_weight or args.auto_candidates
                                  or args.candidates is not None or args.determinization_pool or args.c_scale != 1.0):
        parser.error("search tuning requires positive --simulations")
    args.standard_counts = True
    catalog, _ = load_catalog(args, parser)

    import torch

    from agents.neural import NeuralAgent
    from search.gumbel import SearchConfig, gumbel_search

    torch.set_num_threads(1)
    try:
        engine, arena = _load_arena(args.splendor_zero)
        config = SearchConfig(max(1, args.simulations), plan_prior_weight=args.plan_prior_weight,
                              candidates=args.candidates, auto_candidates=args.auto_candidates, c_scale=args.c_scale,
                              determinization_pool=args.determinization_pool)
        agent = NeuralAgent.from_checkpoint(args.checkpoint, device=args.device)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    def policy(obs, mask, rng):
        if mask.bits.bit_count() == 1:
            return next(mask.actions())
        if args.simulations == 0:
            return agent.select_action(obs, mask)
        root = agent.decide(obs, mask)
        return gumbel_search(obs, mask, root, agent, rng, config).action

    try:
        adapter = ArenaAdapter(catalog, engine.cards(), engine.nobles(), policy)
        if args.opponent == "neural":
            loader = import_module("splendor_zero.nn.onnx_runtime").load_checkpoint
            device = torch.device(args.device)
            opponent = arena.Neural(loader(args.opponent_checkpoint, device), device, args.opponent_simulations)
        else:
            opponent = arena.Baseline(sims=args.opponent_simulations if args.opponent == "l2" else 0)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
    result = arena.paired_agents(arena.External(adapter), opponent, range(args.seed, args.seed + args.pairs),
                                 limit=args.limit, rng_seed=args.rng_seed)
    result.update(rules="splendor-zero-v1", opponent=args.opponent, simulations=args.simulations,
                  opponent_simulations=opponent.sims, plan_prior_weight=args.plan_prior_weight,
                  rng_seed=args.rng_seed, limit=args.limit,
                  search_tuning={key: getattr(args, key) for key in
                                 ("candidates", "auto_candidates", "c_scale", "determinization_pool")})
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"{result['wins']} wins, {result['draws']} draws, {result['losses']} losses, "
              f"{result['unfinished']} unfinished. Report: {args.output}")


if __name__ == "__main__":
    main()
