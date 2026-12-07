import json
import subprocess
import sys
from pathlib import Path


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
    assert [seat["games"] for seat in report["greedy_by_seat"].values()] == [1, 1]
    assert report["engine_steps_per_second"] > 0
    assert report["feature_samples"] == 3 and report["feature_ms_per_step"] > 0
