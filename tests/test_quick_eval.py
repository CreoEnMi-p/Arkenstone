import json
import subprocess
import sys
from pathlib import Path

import eval.quick_eval as evaluation
from agents import GreedyAgent


def test_quick_eval_accepts_external_files_and_writes_json(tmp_path):
    source = Path(__file__).resolve().parent
    output = tmp_path / "eval" / "metrics.json"
    result = subprocess.run(
        [sys.executable, str(source.parent / "eval" / "quick_eval.py"),
         "--cards", str(source / "fixtures" / "cards.json"),
         "--nobles", str(source / "fixtures" / "nobles.json"),
         "--games", "2", "--feature-samples", "3", "--output", str(output)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert json.loads(result.stdout) == report
    assert report["catalog"] == "external"
    assert report["games"] == 2
    assert report["parallel_games"] == 1
    assert report["policy_ms_per_step"] == report["amortized_policy_ms_per_step"]
    assert [seat["games"] for seat in report["greedy_by_seat"].values()] == [1, 1]
    assert report["engine_steps_per_second"] > 0
    assert report["feature_samples"] == 3 and report["feature_ms_per_step"] > 0


def test_batch_latency_measures_the_full_wait_and_reports_amortized_cost_separately(catalog, monkeypatch):
    now = 0

    def clock():
        nonlocal now
        value = now
        now += 1
        return value

    def choose(cases, *_, **_options):
        nonlocal now
        assert len(cases) == 2
        now += 79_999_999
        return [policy.select_action(obs, mask) for policy, obs, mask, _ in cases]

    monkeypatch.setattr(evaluation, "perf_counter_ns", clock)
    monkeypatch.setattr(evaluation, "choose_batch", choose)
    report = evaluation.quick_eval(catalog, games=2, parallel_games=2, names=("a", "b"),
                                   opponent=lambda seed: GreedyAgent())
    assert report["policy_ms_per_step"] == 80
    assert report["amortized_policy_ms_per_step"] == 40
    for metrics in report["policy_metrics"].values():
        assert metrics["mean_step_ms"] == metrics["p95_step_ms"] == 80
