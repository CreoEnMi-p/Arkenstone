"""CLI coverage for mixed model layouts with a legacy API 3 extension."""

import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import engine.native as native
from eval.quick_eval import main
from nn.checkpoints import save_checkpoint
from nn.models import ModelConfig, build_model


@pytest.mark.parametrize("color_seat", ["a", "b"])
def test_quick_eval_requires_color_support_for_both_sides(tmp_path, monkeypatch, capsys, color_seat):
    # An older API 3 wheel has the base ABI but lacks the color layout capability.
    monkeypatch.setattr(native, "import_module", lambda name: SimpleNamespace(API_VERSION=3))
    checkpoints = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(240)
        for seat in ("a", "b"):
            arch = "color_attention" if seat == color_seat else "entity_attention"
            model = build_model(ModelConfig(arch, d_model=16, n_layers=1, use_domain_physics=False))
            checkpoints[seat] = tmp_path / f"{seat}.pt"
            save_checkpoint(checkpoints[seat], model, seed=240, training={})

    args = ["quick_eval", "--agent-a", "hybrid", "--agent-b", "hybrid",
            "--checkpoint-a", str(checkpoints["a"]), "--checkpoint-b", str(checkpoints["b"]),
            "--games", "2", "--parallel-games", "2", "--hybrid-mode", "always",
            "--simulations", "4", "--search-depth", "1", "--no-endgame", "--seed", "240"]
    monkeypatch.setattr(sys, "argv", [*args, "--backend", "rust"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    rejected = capsys.readouterr()
    assert "arkenstone-native >= 0.3.2" in rejected.err
    assert rejected.out == ""

    monkeypatch.setattr(sys, "argv", [*args, "--backend", "auto"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["backend"] == "python"
    assert {game["contender_seat"] for game in report["game_results"]} == {0, 1}
    assert all(report["policy_metrics"][name]["gumbel_trigger_rate"] > 0 for name in ("hybrid_a", "hybrid_b"))
