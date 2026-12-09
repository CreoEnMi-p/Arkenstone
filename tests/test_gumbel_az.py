import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from nn.checkpoints import load_checkpoint, save_checkpoint
from nn.models import ModelConfig, Prediction, build_model
from train.data import Batch
from train.gumbel_az import _fresh_value_loss, _losses, _parse, _prune_waves, _selection_score, main
from train.replay import ReplayCredit, ReplayRing


def _batch(start, count):
    rows = torch.arange(start, start + count, dtype=torch.int64)
    return Batch(rows[:, None, None].float(), torch.ones(count, 2, dtype=torch.bool), rows,
                 torch.ones(count), torch.zeros(count, 2, 5), torch.ones(count, 2, 5), torch.ones(count))


def test_fast_rows_train_value_and_auxiliary_but_have_no_policy_gradient():
    batch = _batch(0, 2)
    policy = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    logits = torch.zeros(2, 2, requires_grad=True)
    values = torch.zeros(2, requires_grad=True)
    horizons = torch.zeros((2, 2, 5), requires_grad=True)
    scores = torch.zeros(2, requires_grad=True)
    prediction = Prediction(logits, values, horizons, scores)
    losses = _losses(prediction, batch, policy, torch.tensor([True, False]))
    sum(losses).backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.5, 0.5], [0.0, 0.0]]))
    assert values.grad[1] != 0 and horizons.grad[1].abs().sum() > 0 and scores.grad[1] != 0
    assert _losses(prediction, batch, policy, torch.tensor([False, False]))[0] == 0


@pytest.mark.parametrize("mapped", [False, True])
def test_replay_wrap_and_oversized_append_preserve_aligned_targets(mapped, tmp_path, monkeypatch):
    path = tmp_path / "positions.npy" if mapped else None
    monkeypatch.setattr(torch, "randint", lambda high, shape: torch.arange(high))
    with ReplayRing(4, path) as replay:
        for start, count, expected in ((0, 3, [0, 1, 2]), (3, 2, [1, 2, 3, 4]), (5, 7, [8, 9, 10, 11])):
            batch = _batch(start, count)
            replay.append(batch, batch.actions[:, None].float(), batch.actions.remainder(2).bool())
            sample, policy, mask = replay.sample(4, torch.device("cpu"))
            assert sorted(sample.actions.tolist()) == expected
            torch.testing.assert_close(policy[:, 0], sample.actions.float())
            torch.testing.assert_close(mask, sample.actions.remainder(2).bool())
            recent, _, _ = replay.recent_value_batch(count, 8, torch.device("cpu"))
            assert recent.flatten().tolist() == list(range(start + count - min(count, 4), start + count))


def test_fresh_value_loss_scores_terminal_wdl_on_only_new_rows():
    class MonitorModel:
        config = ModelConfig("mlp", wdl=True)

        def training_outputs(self, tokens, masks):
            assert tokens.flatten().tolist() == [3., 4., 5.]
            assert not torch.is_grad_enabled()
            return (SimpleNamespace(value=logits),)

    logits = torch.tensor([[1., 2., 3.], [1., 2., 3.], [3., 2., 1.]])
    outcomes = torch.tensor([-1., 0., 1.])
    with ReplayRing(4, window_scale=0.1) as replay:
        for batch in (_batch(0, 3), replace(_batch(3, 3), outcomes=outcomes)):
            replay.append(batch, torch.zeros(3, 2), torch.ones(3, dtype=torch.bool))
        rng = torch.get_rng_state()
        loss = _fresh_value_loss(MonitorModel(), replay, 3, torch.device("cpu"), amp=False)
        assert torch.equal(torch.get_rng_state(), rng)
    assert loss == pytest.approx(torch.nn.functional.cross_entropy(logits, outcomes.long() + 1).item())


def test_replay_credit_carries_fractions_in_sample_units():
    credit = ReplayCredit(1.75, 4)
    assert credit.earn(3) == 1 and credit.balance == Fraction(5, 4)
    resumed = ReplayCredit(1.75, 4, credit.balance)
    assert resumed.earn(1) == 0 and resumed.balance == 3
    assert resumed.earn(3) == 2 and resumed.balance == Fraction(1, 4)


def test_resume_restores_model_optimizer_and_rng_while_rebuilding_replay(tmp_path, capsys, monkeypatch):
    first, resumed = tmp_path / "first", tmp_path / "resume"
    options = ["--smoke", "--arch", "mlp", "--games-per-wave", "2", "--num-workers", "2",
               "--warmup-games", "2", "--batch-size", "16", "--replay-ratio", "0.75",
               "--replay-capacity", "256", "--fast-simulations", "1", "--deep-simulations", "4",
               "--eval-simulations", "1", "--no-final-eval"]
    main([*options, "--waves", "1", "--output-dir", str(first)])
    initial, meta = load_checkpoint(first / "last.pt", load_training_state=True)
    saved = meta["training_state"]
    assert saved["games"] == 2 and saved["scheduler"]["last_epoch"] > 0
    main([*options, "--waves", "2", "--output-dir", str(resumed), "--resume", str(first / "last.pt")])
    model, meta = load_checkpoint(resumed / "last.pt", load_training_state=True)
    state = meta["training_state"]
    row = state["progress"][-1]
    assert state["games"] == 4 and row["wave"] == 2 and row["optimizer_steps"] > 0
    assert row["replay_size"] == min(256, row["positions"])
    assert state["scheduler"]["last_epoch"] == saved["scheduler"]["last_epoch"] + row["optimizer_steps"]
    assert state["python_rng"] != saved["python_rng"] and not torch.equal(state["torch_rng"], saved["torch_rng"])
    assert state["optimizer"]["state"] and any(
        not torch.equal(value, initial.state_dict()[key]) for key, value in model.state_dict().items()
    )
    assert row["selection"]["seed"] == saved["progress"][0]["selection"]["seed"]
    assert row["mean_rounds"] > 0 and row["fresh_value_loss"] is None
    _, best = load_checkpoint(resumed / "best.pt")
    assert best["training"]["wave"] in (1, 2)
    _, archive = load_checkpoint(resumed / "wave-0002.pt", load_training_state=True)
    assert archive["training"]["wave"] == 2 and "training_state" not in archive
    assert (first / "wave-0001.pt").is_file()
    log = json.loads((resumed / "gumbel_az.json").read_text())
    assert len(log["waves"]) == 2 and set(row["selection"]["opponents"]) == {"greedy", "reference"}

    def unexpected_pool(*args, **kwargs):
        pytest.fail("conflicting output should be rejected before starting training")

    monkeypatch.setattr("train.gumbel_az.ParallelGames", unexpected_pool)
    cases = [(first / "last.pt", resumed, "already contains Gumbel-AZ outputs")]
    for name, message in (("wave-0002.pt", "numbered snapshots newer"),
                          ("gumbel_az.json", "records training beyond")):
        output = tmp_path / Path(name).stem
        output.mkdir()
        old = output / "last.pt"
        old.write_bytes((first / "last.pt").read_bytes())
        (output / name).write_bytes((resumed / name).read_bytes())
        cases.append((old, output, message))

    for checkpoint, output, message in cases:
        before = {path.name: path.read_bytes() for path in output.iterdir()}
        with pytest.raises(SystemExit) as error:
            main([*options, "--backend", "python", "--waves", "3",
                  "--resume", str(checkpoint), "--output-dir", str(output)])
        assert error.value.code == 2
        assert message in capsys.readouterr().err
        assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_fresh_checkpoint_run_rejects_output_with_old_numbered_snapshots(tmp_path, capsys, monkeypatch):
    def unexpected_pool(*args, **kwargs):
        pytest.fail("conflicting output should be rejected before starting training")

    monkeypatch.setattr("train.gumbel_az.ParallelGames", unexpected_pool)
    model = build_model(ModelConfig(architecture="mlp", hidden=8))
    initial = tmp_path / "initial.pt"
    save_checkpoint(initial, model, seed=42, training={})
    output = tmp_path / "occupied"
    output.mkdir()
    names = ("wave-0098.pt", "wave-0099.pt", "wave-0100.pt")
    for name in names:
        (output / name).write_text(name, encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main(["--smoke", "--backend", "python", "--checkpoint", str(initial), "--output-dir", str(output)])

    assert error.value.code == 2
    assert "a new --output-dir" in capsys.readouterr().err
    assert {p.name: p.read_text(encoding="utf-8") for p in output.iterdir()} == {name: name for name in names}


def test_keep_last_prunes_only_old_numbered_wave_files(tmp_path):
    _, args, _ = _parse(["--output-dir", str(tmp_path)])
    names = ("wave-0007.pt", "wave-0008.pt", "wave-9998.pt", "wave-9999.pt", "wave-10000.pt")
    protected = ("best.pt", "last.pt", "wave-3.pt", "wave-00017.pt", "wave-0001.pt.tmp", "wave-notes.pt")
    for name in (*names, *protected):
        (tmp_path / name).write_text(name)
    (tmp_path / "wave-9997.pt").mkdir()
    _prune_waves(tmp_path, args.keep_last)
    assert not any((tmp_path / name).exists() for name in names[:2])
    for name in (*names[2:], *protected):
        assert (tmp_path / name).read_text() == name
    assert (tmp_path / "wave-9997.pt").is_dir()


def test_reference_weight_can_reverse_greedy_specialist_preference():
    def evaluation(greedy, reference):
        return {"opponents": {"greedy": {"mean_outcome": greedy, "mean_score_diff": 1.0},
                              "reference": {"mean_outcome": reference, "mean_score_diff": 2.0}}}

    greedy_specialist = evaluation(1, -0.5)
    stronger_against_reference = evaluation(0, 0.25)
    assert _selection_score(greedy_specialist) == (0.5, 3)
    assert _selection_score(greedy_specialist) > _selection_score(stronger_against_reference)
    assert _selection_score(greedy_specialist, 0.8) < _selection_score(stronger_against_reference, 0.8)
