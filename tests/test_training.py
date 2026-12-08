import json

import pytest

torch = pytest.importorskip("torch")

from engine import Action, Card, Catalog, Noble, Phase, Rules, WorldState
from nn.checkpoints import load_checkpoint
from train.common import model_config
from train.data import EpisodeTrace, Timing, horizon_targets
from train.smoke import main as smoke_main
from train import ppo
from nn.models import ModelConfig, build_model


def test_deadline_labels_use_each_seats_own_turns_and_mask_censoring():
    timing = Timing((3, 4), (False, False))
    targets, valid = horizon_targets(timing, 1, (5, None), (5, 7))
    assert targets == ((False,) * 5, (False, True, True, True, True))
    assert valid == ((True, True, True, False, False), (True,) * 5)


def test_scoring_microstep_does_not_advance_the_horizon_clock():
    card = Card(1, 1, 15, 0, (0,) * 5)
    nobles = (Noble(1, 3, (1, 0, 0, 0, 0)), Noble(2, 3, (1, 0, 0, 0, 0)))
    world = WorldState.new(Catalog((card,), nobles), rules=Rules(target_points=15), seed=5)
    trace = EpisodeTrace(world)
    before = trace.timing()
    trace.step(Action.BUY_MARKET)
    assert world.phase is Phase.CHOOSE_NOBLE
    assert trace.timing() == Timing((0, 0), (True, False))
    attained = trace.timing()
    trace.step(Action.CHOOSE_NOBLE)
    trace.step(next(world.legal_mask().actions()))
    assert world.winners == (0,)
    assert trace.first_hit == [1, None] and trace.completed == [1, 1]
    for frame in (before, attained):
        targets, valid = horizon_targets(frame, 0, tuple(trace.first_hit), tuple(trace.completed))
        assert targets == ((True,) * 5, (False,) * 5)
        assert valid == ((True,) * 5, (True, False, False, False, False))


@pytest.mark.parametrize("architecture", ["mlp", "entity_attention"])
def test_cpu_bc_ppo_and_paired_eval_smoke(tmp_path, architecture):
    smoke_main(["--arch", architecture, "--output-dir", str(tmp_path)])
    weights = {}
    for checkpoint in ("bc.pt", "best.pt", "last.pt"):
        model, metadata = load_checkpoint(tmp_path / checkpoint)
        assert model.config.architecture == architecture
        assert metadata["seed"] == 42
        weights[checkpoint] = model.state_dict()
    assert all(torch.isfinite(weight).all() for weight in weights["last.pt"].values())
    assert any(not torch.equal(initial, weights["last.pt"][name]) for name, initial in weights["bc.pt"].items())
    bc = json.loads((tmp_path / "bc.json").read_text(encoding="utf-8"))
    ppo = json.loads((tmp_path / "ppo.json").read_text(encoding="utf-8"))
    evaluation = json.loads((tmp_path / "quick-eval.json").read_text(encoding="utf-8"))
    assert bc["train_examples"] and bc["validation_examples"]
    assert 0.0 <= bc["epochs"][0]["validation"]["top1"] <= 1.0
    assert all(record["samples"] for record in ppo["updates"])
    assert set(ppo["updates"][-1]["evaluation"]) == {"history_update", "history", "greedy"}
    assert ppo["updates"][-1]["evaluation"]["history_update"] == 1
    assert evaluation["catalog"] == "synthetic"
    for opponent in ("random", "greedy"):
        assert evaluation[opponent]["games"] == 2
        assert f"{architecture}_win_rate" in evaluation[opponent]


@pytest.mark.parametrize("options, expected", [([], 0.0), (["--eval-temperature", "0.4"], 0.4)])
def test_ppo_matchups_use_configured_evaluation_temperature(catalog, monkeypatch, tmp_path, options, expected):
    _, args = ppo._parse(["--from-scratch", "--output-dir", str(tmp_path), *options])
    model = build_model(ModelConfig("mlp", hidden=16))
    observed = []

    def record(catalog, games, seed, *, contender, opponent, names):
        observed.append(contender(seed).temperature)
        if names[-1] == "history":
            observed.append(opponent(seed).temperature)
        return {}

    monkeypatch.setattr(ppo, "quick_eval", record)
    ppo._matchups(catalog, model, model, args)
    assert observed == [expected, expected, expected]


@pytest.mark.parametrize(("flags", "expected"), [
    ([], ("entity_attention", 128, 3)),
    (["--arch", "color_attention"], ("color_attention", 128, 4)),
    (["--preset", "compact"], ("color_attention", 128, 4)),
    (["--preset", "expanded"], ("color_attention", 192, 5)),
])
def test_fresh_training_requires_explicit_color_opt_in(tmp_path, flags, expected):
    _, args = ppo._parse(["--from-scratch", "--output-dir", str(tmp_path), *flags])
    config = model_config(args)
    assert (config.architecture, config.d_model, config.n_layers) == expected
