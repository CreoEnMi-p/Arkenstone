"""Integration against an unmodified, separately built Splendor-Ref checkout."""

from dataclasses import replace
import os
from pathlib import Path
from random import Random
from subprocess import run

import pytest

from agents import GreedyAgent, RandomAgent
from engine import Action, Phase, WorldState
from engine.actions import MARKET_WIDTH
from eval.splendor_ref_arena import RefCatalog, RefTable, advance, play_game


def _main_key(command):
    words = command.split()
    if words[0] == "TAKE":
        end = words.index("RETURN") if "RETURN" in words else len(words)
        return "TAKE", *sorted(words[1:end])
    return tuple(words[:2])


def _synchronize_draw(world, action, successor):
    if Action.RESERVE_DECK <= action < Action.PASS:
        level = action - Action.RESERVE_DECK
        card = successor.players[world.active_player].reserves[-1].card
    elif Action.BUY_MARKET <= action < Action.BUY_RESERVED:
        slot = action - Action.BUY_MARKET
        level, card = slot // MARKET_WIDTH, successor.market[slot]
    elif Action.RESERVE_MARKET <= action < Action.RESERVE_DECK:
        slot = action - Action.RESERVE_MARKET
        level, card = slot // MARKET_WIDTH, successor.market[slot]
    else:
        return
    if card is not None:
        deck = world.decks[level]
        index = deck.index(card)
        deck[index], deck[-1] = deck[-1], deck[index]


@pytest.fixture
def ref():
    if "SPLENDOR_REF" not in os.environ:
        pytest.skip("set SPLENDOR_REF to the pinned third-party checkout")
    ref_dir = Path(os.environ["SPLENDOR_REF"]).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    executable = ref_dir / f"referee{suffix}"
    legal = ref_dir / f"ref_legal{suffix}"
    catalog = RefCatalog.load(
        Path(os.environ.get("SPLENDOR_CARDS", "local-data/cards.json")),
        Path(os.environ.get("SPLENDOR_NOBLES", "local-data/nobles.json")),
        ref_dir,
    )
    # Ensure parity is by tuple, including when local IDs and order differ.
    catalog = RefCatalog(
        type(catalog.local)(
            tuple(replace(card, id=card.id + 1000) for card in reversed(catalog.local.cards)),
            tuple(replace(noble, id=noble.id + 2000) for noble in reversed(catalog.local.nobles)),
        ),
        type(catalog.local).load(ref_dir / "cards.json", ref_dir / "nobles.json"),
    )
    return ref_dir, executable, legal, catalog


@pytest.mark.parametrize("seed,seat", [(40090 + n // 2, n % 2) for n in range(10)])
def test_complete_ref_game(ref, seed, seat):
    ref_dir, executable, legal, catalog = ref

    def audit(cwd, board_seed, snapshots, decisions):
        commands = "".join(decision.command + "\n" for decision in decisions)
        result = run([str(legal), str(board_seed)], input=commands, cwd=cwd,
                     capture_output=True, encoding="utf-8", check=True, timeout=30)
        table = RefTable(catalog)
        initial = table.observation(snapshots[0], omniscient=True)
        world = WorldState.sample(initial, Random(board_seed))
        for frame, after, decision, native in zip(
            snapshots[:-1], snapshots[1:], decisions, result.stdout.splitlines(), strict=True,
        ):
            assert {_main_key(" ".join(key)) for key in decision.legal_main} == {
                _main_key(command) for command in native.strip().split("\t")
            }
            table.record(frame, decision.command)
            successor = table.observation(after, omniscient=True)
            _synchronize_draw(world, decision.actions[0], successor)
            buying = decision.command.startswith("BUY ")
            for action in decision.actions:
                advance(world, action, buying=buying)
            view = world.get_observation(successor.viewer)
            full = replace(view, players=tuple(
                world.get_observation(p).players[p] for p in range(len(view.players))
            ))
            assert replace(full, phase=Phase.MAIN_ACTION, winners=None,
                           nobles=tuple(n for n in full.nobles if n is not None)) == successor
        assert world.phase is Phase.TERMINAL

    game = play_game(executable, ref_dir, catalog, seed, seat, (GreedyAgent(), RandomAgent(seed)), audit=audit)
    assert game["turns"] > 0
