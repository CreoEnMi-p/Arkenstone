"""Check the native away-policy return mask independently of subprocesses."""

from math import exp
from types import SimpleNamespace

import numpy as np
import pytest

from engine import Action, Catalog, Phase, WorldState
from engine.catalog_cli import FIXTURE_DIR
from eval.alpha_zero_arena import PASS, RETURN, TAKE, AwaySearch


class Backend:
    def pack(self, view):
        return view

    def encode(self, views, masks, *_args, **_kwargs):
        return views, masks


class Scorer:
    def predict(self, views, masks):
        rows = np.zeros((len(views), 81))
        for i, (view, mask) in enumerate(zip(views, masks, strict=True)):
            if view.phase is Phase.DISCARD_GEMS:
                assert mask.bits == 1 << Action.DISCARD
                rows[i, Action.DISCARD] = -5
            else:
                rows[i, Action.TAKE_DISTINCT] = 4
                rows[i, Action.PASS] = -8
        return rows, np.zeros(len(views))


def policy(tokens, legal):
    catalog = Catalog.load(FIXTURE_DIR / "cards.json", FIXTURE_DIR / "nobles.json")
    world = WorldState.new(catalog, seed=42)
    world.players[0].tokens[:] = tokens
    view = world.get_observation(0)
    search = object.__new__(AwaySearch)
    search.bridge = SimpleNamespace(main={TAKE: Action.TAKE_DISTINCT, PASS: Action.PASS}, returns={RETURN: (0,)})
    search.engine = SimpleNamespace(
        backend=Backend(), model=SimpleNamespace(config=SimpleNamespace(physics_enabled=True, color_entities=True))
    )
    search.scorer = Scorer()
    return search.evaluate([(view, legal)])[0][0]


@pytest.mark.parametrize("tokens", [(3, 1, 0, 0, 0, 0), (4, 4, 1, 0, 0, 0)])
def test_voluntary_return_has_zero_prior_below_hand_limit(tokens):
    priors = policy(tokens, (TAKE, RETURN, PASS))
    assert set(priors) == {TAKE, PASS}
    assert sum(priors.get(action, 0.0) for action in range(RETURN, PASS)) == 0


def test_full_hand_return_keeps_its_raw_logit():
    priors = policy((4, 4, 2, 0, 0, 0), (TAKE, RETURN, PASS))
    assert priors[RETURN] / priors[TAKE] == pytest.approx(exp(-9))


def test_return_is_available_when_it_is_the_only_legal_choice():
    assert policy((1, 0, 0, 0, 0, 0), (RETURN,)) == {RETURN: 1.0}
