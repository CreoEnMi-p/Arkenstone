import json
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from nn.checkpoints import load_checkpoint
from nn.models import Prediction
from train.data import Batch
from train.gumbel_az import _losses, main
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


def test_replay_credit_carries_fractions_in_sample_units():
    credit = ReplayCredit(1.75, 4)
    assert credit.earn(3) == 1 and credit.balance == Fraction(5, 4)
    resumed = ReplayCredit(1.75, 4, credit.balance)
    assert resumed.earn(1) == 0 and resumed.balance == 3
    assert resumed.earn(3) == 2 and resumed.balance == Fraction(1, 4)


def test_resume_restores_model_optimizer_and_rng_while_rebuilding_replay(tmp_path):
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
    _, best = load_checkpoint(resumed / "best.pt")
    assert best["training"]["wave"] in (1, 2)
    log = json.loads((resumed / "gumbel_az.json").read_text())
    assert len(log["waves"]) == 2 and set(row["selection"]["opponents"]) == {"greedy", "reference"}
