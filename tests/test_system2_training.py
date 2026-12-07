import json
from argparse import Namespace
from math import isfinite

import pytest

torch = pytest.importorskip("torch")

from nn.checkpoints import load_checkpoint, save_checkpoint
from nn.models import ModelConfig, build_model
from nn.encoding import encode_observation
from engine import WorldState
from train.data import Example, Frame, Timing
from train.distill import main as distill_main
from train.ppo import RolloutStep, _update
from train.system2_smoke import main


def test_cpu_parallel_ppo_distill_and_hybrid_eval(tmp_path):
    main(["--output-dir", str(tmp_path)])
    updates = json.loads((tmp_path / "ppo.json").read_text())["updates"]
    assert updates[0]["critic_warmup"] and not updates[1]["critic_warmup"]
    assert updates[0]["lr"] > updates[1]["lr"] and updates[0]["mean_inference_batch_size"] > 1
    distilled = json.loads((tmp_path / "distill.json").read_text())
    assert isfinite(distilled["epochs"][0]["loss"]) and distilled["collection"]["gumbel"] > 0
    assert distilled["collection"]["mean_root_batch_size"] > 1
    model, metadata = load_checkpoint(tmp_path / "distilled.pt")
    assert model.config.architecture == "entity_attention" and metadata["training"]["stage"] == "distill"
    report = json.loads((tmp_path / "hybrid-eval.json").read_text())
    assert report["games"] == 2 and report["system2_trigger_rate"] > 0
    assert report["p95_step_ms"] > 0 and report["game_telemetry"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_distillation_samples_and_updates_weights(tmp_path):
    torch.manual_seed(11)
    teacher = build_model(ModelConfig(use_domain_physics=False, d_model=16, n_layers=1))
    checkpoint = tmp_path / "teacher.pt"
    save_checkpoint(checkpoint, teacher, seed=11, training={"stage": "fixture"})
    options = ["--smoke", "--device", "cuda", "--checkpoint", str(checkpoint), "--output-dir", str(tmp_path),
               "--num-workers", "2"]
    if torch.cuda.is_bf16_supported():
        options.append("--amp")
    distill_main(options)
    log = json.loads((tmp_path / "distill.json").read_text())
    assert log["collection"]["mean_root_batch_size"] > 1 and log["collection"]["gumbel"] > 0
    assert isfinite(log["epochs"][0]["loss"])
    student, _ = load_checkpoint(tmp_path / "distilled.pt")
    assert any(not torch.equal(weight, student.state_dict()[key]) for key, weight in teacher.state_dict().items())


def test_warmup_freezes_policy_and_kl_stops_before_an_optimizer_step(catalog):
    device = torch.device("cpu")
    model = build_model(ModelConfig("mlp", hidden=16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    world = WorldState.new(catalog, seed=11)
    mask = world.legal_mask()
    action = next(mask.actions())
    tokens, legal = encode_observation(world.get_observation(0), mask, use_domain_physics=False)
    frame = Frame(tokens, legal, action, 0, Timing((0, 0), (False, False)))
    example = Example(frame, 1.0, ((True,) * 5,) * 2, ((True,) * 5,) * 2, 1.0)
    steps = [RolloutStep(example, -8.0, 1.0, 1.0)]
    args = Namespace(epochs=1, batch_size=1, amp=False, clip=0.2, target_kl=0.02, value_weight=0.5,
                     horizon_weight=0.25, score_weight=0.075, entropy_weight=0.01)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    warmup = _update(model, optimizer, steps, args, device, warmup=True)
    after = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    assert warmup["optimizer_steps"] == 1
    assert all(torch.equal(value, after[key]) for key, value in before.items() if not key.startswith("outcomes."))
    assert not torch.equal(before["outcomes.value_head.weight"], after["outcomes.value_head.weight"])
    stopped = _update(model, optimizer, steps, args, device)
    assert stopped["optimizer_steps"] == 0 and stopped["early_stop_kl"] > args.target_kl
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in after.items())
