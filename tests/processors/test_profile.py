import argparse
import json

from tperf.memory.report import build
from tperf.processors.profile import write_profile


def test_processors_profile_is_a_time_and_memory_report(tmp_path):
    scenarios = tmp_path / "processors.jsonl"
    scenarios.write_text('# comment\n{"model": "m", "inputs": "images-mixed", "batch": 8}\n')
    (tmp_path / "python.folded").write_text(
        "process 1:python;thread 0x1:MainThread;run (/src/tperf/processors/bench.py:200);"
        "resize (/x/transformers/image_processing_utils.py:50) 30\n"
    )
    a = argparse.Namespace(scenarios=scenarios, out=tmp_path, commit="abc123")
    write_profile(a, ["host pass exited 1"])
    profile = json.loads((tmp_path / "profile.json").read_text())
    assert profile["kind"] == "processors" and len(profile["scenarios"]) == 1
    assert json.loads((tmp_path / "python_summary.json").read_text())["processors"] is True
    build(tmp_path)
    time = (tmp_path / "time.html").read_text()
    assert "Time profile: multimodal processors" in time and "every scenario" in time
    assert "no memory pass" in (tmp_path / "report.html").read_text()  # no recording made it
