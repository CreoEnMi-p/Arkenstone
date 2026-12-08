from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from engine import WorldState
from engine.state import ReservedCard
from nn.checkpoints import load_checkpoint
from nn.encoding import NOBLE_START, OPP_RESERVE_START, SELF_RESERVE_START, encode_observation
from nn.models import SCORE_BINS, ModelConfig, build_model
from train.data import Batch, EpisodeTrace, Frame, IGNORE_TARGET, entity_ids, next_opponent_actions
from train.gumbel_az import _parse, _signal_options, _update, main
from train.replay import ReplayRing
from train.signals import EXPERIMENT, masked_class_loss, score_distribution, update_ema, value_loss


def test_terminal_ownership_follows_original_visible_ids_and_viewer(catalog):
    world = WorldState.new(catalog, seed=2701)
    own_card, rival_card, untouched = world.market[:3]
    own_reserve, blind_reserve, public_reserve = world.decks[0][:3]
    world.players[0].reserves[:] = [ReservedCard(own_reserve, True)]
    world.players[1].reserves[:] = [ReservedCard(blind_reserve, True), ReservedCard(public_reserve, False)]
    noble = world.nobles[0]
    world.market[3] = None
    trace = EpisodeTrace(world)
    null = torch.empty(0)
    first, second = [Frame(null, null, 0, seat, trace.timing(), entity_ids(world.get_observation(seat)))
                     for seat in range(2)]

    world.market[:3] = [untouched, None, None]
    world.players[0].purchased.extend((own_card, public_reserve))
    world.players[1].purchased.extend((rival_card, own_reserve, blind_reserve))
    world.players[1].nobles.append(noble)
    world.winners = (1,)
    result = trace.result(record_owners=True)
    a, b = result.example(first).ownership, result.example(second).ownership
    assert a[:4] == (0, 1, 2, IGNORE_TARGET)
    assert b[:4] == (1, 0, 2, IGNORE_TARGET)
    assert a[SELF_RESERVE_START:SELF_RESERVE_START + 2] == (1, IGNORE_TARGET)
    assert a[OPP_RESERVE_START:OPP_RESERVE_START + 2] == (IGNORE_TARGET, 0)
    assert b[SELF_RESERVE_START:SELF_RESERVE_START + 2] == (0, 1)
    assert (a[NOBLE_START], b[NOBLE_START]) == (1, 0)


def test_opponent_target_is_first_action_after_turn_switch(catalog):
    trace = EpisodeTrace(WorldState.new(catalog, seed=2))
    null = torch.empty(0)
    frames = tuple(Frame(null, null, action, seat, trace.timing())
                   for action, seat in enumerate((0, 0, 1, 1, 1, 0, 0)))
    assert next_opponent_actions(frames).tolist() == [2, 2, 5, 5, 5, IGNORE_TARGET, IGNORE_TARGET]


def test_default_wdl_match_targets_exactly_and_logit_losses_stay_finite(tmp_path):
    _, args, _ = _parse(["--output-dir", str(tmp_path), "--training-signals"])
    signals = _signal_options(args, build_model(ModelConfig(hidden=8, d_model=8, n_layers=1)), None)
    assert signals == EXPERIMENT
    assert (signals.search_value_weight, signals.fast_policy_weight, signals.opp_policy_weight) == (0, 0, 0)
    z = torch.tensor([-1., 0., 1.])
    logits = torch.tensor([[1000., 0., -1000.], [1000., -1000., 0.], [0., -1000., 1000.]], requires_grad=True)
    loss = value_loss(logits, z, -z, wdl=True, weight=signals.search_value_weight)
    torch.testing.assert_close(loss, F.cross_entropy(logits, torch.tensor([0, 1, 2])), rtol=0, atol=0)
    assert value_loss(logits, z, -z, wdl=True, weight=0.25) != loss
    torch.testing.assert_close(value_loss(logits, z, torch.full_like(z, float("nan")), wdl=True, weight=0.25), loss)
    loss.backward()
    assert logits.grad.isfinite().all()

    targets = score_distribution(torch.tensor([-100., 0., 100.], dtype=torch.bfloat16))
    assert targets.shape == (3, SCORE_BINS) and (targets >= 0).all()
    torch.testing.assert_close(targets.sum(-1), torch.ones(3))
    torch.testing.assert_close(targets[0], targets[-1].flip(0))
    assert targets.argmax(-1).tolist() == [0, SCORE_BINS // 2, SCORE_BINS - 1]
    scores = torch.linspace(-1000., 1000., SCORE_BINS).repeat(3, 1).requires_grad_()
    score_loss = F.cross_entropy(scores, targets)
    score_loss.backward()
    assert score_loss.isfinite() and scores.grad.isfinite().all()


def test_empty_auxiliary_labels_have_zero_loss_and_gradient():
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    loss = masked_class_loss(logits, torch.full((1, 3), IGNORE_TARGET, dtype=torch.int8))
    loss.backward()
    assert loss == 0 and torch.count_nonzero(logits.grad) == 0


def test_shared_replay_update_accepts_distribution_checkpoint_without_signal_flags(catalog):
    world = WorldState.new(catalog, seed=2705)
    mask = world.legal_mask()
    tokens, legal = encode_observation(world.get_observation(0), mask, use_domain_physics=False)
    action = next(mask.actions())
    batch = Batch(tokens[None], legal[None], torch.tensor([action]), torch.tensor([1.0]),
                  torch.ones(1, 2, 5), torch.ones(1, 2, 5), torch.zeros(1))
    model = build_model(ModelConfig(d_model=8, n_layers=1, use_domain_physics=False, wdl=True, hl_gauss=True))
    optimizer = torch.optim.AdamW(model.parameters())
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with ReplayRing(1) as replay:
        replay.append(batch, F.one_hot(batch.actions, legal.numel()).float(), torch.ones(1, dtype=torch.bool))
        losses = _update(model, replay, optimizer, schedule, SimpleNamespace(batch_size=1, amp=False),
                         torch.device("cpu"), 1)
    assert 0 < losses["value_loss"] < 10 and 0 < losses["score_diff_loss"] < 10


def test_dynamic_replay_only_samples_recent_physical_rows_and_keeps_optional_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(torch, "randint", lambda high, shape: torch.arange(high))
    with ReplayRing(7, tmp_path / "replay.npy", window_scale=1) as replay:
        for first, last, expected in ((0, 4, [2, 3]), (4, 9, [4, 5, 6, 7, 8]), (9, 22, list(range(15, 22)))):
            x = torch.arange(first, last)
            batch = Batch(x[:, None, None].float(), x[:, None].bool(), x, x.float(), x[:, None], x[:, None].bool(),
                          x.float(), ownership=x[:, None].to(torch.int8), search_values=-x.float())
            replay.append(batch, x[:, None].float(), x.bool())
            sample, policy, mask = replay.sample(len(expected), torch.device("cpu"))
            assert replay.seen == last and replay.window == len(expected)
            assert sample.actions.tolist() == expected and sample.opp_actions is None
            torch.testing.assert_close(sample.ownership[:, 0].long(), sample.actions)
            torch.testing.assert_close(sample.search_values, -policy.squeeze(-1))
            torch.testing.assert_close(mask, sample.actions.bool())


def test_training_signals_resume_keeps_ema_auxiliary_heads_and_window_age(tmp_path, monkeypatch):
    output = tmp_path / "run"
    args = ["--smoke", "--backend", "python", "--games-per-wave", "2", "--num-workers", "2",
            "--warmup-games", "1", "--batch-size", "32", "--fast-simulations", "1", "--deep-simulations", "2",
            "--eval-simulations", "1", "--no-final-eval", "--output-dir", str(output)]
    main([*args, "--training-signals", "--opp-policy-weight", "0.1", "--fast-policy-weight", "0.1", "--waves", "1"])
    last = output / "last.pt"
    model, meta = load_checkpoint(last, load_training_state=True)
    first = meta["training_state"]
    assert model.config.wdl and model.config.hl_gauss
    assert "ownership_loss" in first["progress"][-1] and "opp_policy_loss" in first["progress"][-1]
    snapshot, _ = load_checkpoint(output / "wave-0001.pt")
    for name, value in snapshot.state_dict().items():
        torch.testing.assert_close(value, first["ema_weights"][name], rtol=0, atol=0)
    assert any(not torch.equal(value, first["ema_weights"][name]) for name, value in model.state_dict().items())

    updates = 0

    def check_first_ema_update(ema, current, decay):
        nonlocal updates
        if updates == 0:
            for name, value in ema.state_dict().items():
                torch.testing.assert_close(value, first["ema_weights"][name], rtol=0, atol=0)
        updates += 1
        update_ema(ema, current, decay)

    monkeypatch.setattr("train.gumbel_az.update_ema", check_first_ema_update)
    # No need to repeat the experimental flags when continuing a run.
    main([*args, "--waves", "2", "--resume", str(last)])
    _, meta = load_checkpoint(last, load_training_state=True)
    second = meta["training_state"]
    assert updates > 0
    assert second["contract"] == first["contract"]
    assert second["replay_seen"] == first["replay_seen"] + second["progress"][-1]["positions"]
    assert second["progress"][-1]["replay_size"] == second["progress"][-1]["positions"]
    assert all(not torch.equal(value, second["rollout_heads"][name]) for name, value in first["rollout_heads"].items())
    assert all("ownership" not in key and "opponent" not in key for key in snapshot.state_dict())
    with pytest.raises(SystemExit):
        main([*args, "--waves", "3", "--resume", str(last), "--no-wdl"])
