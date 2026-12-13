import json

from tperf.memory import profile

P = "/r/src/tperf/memory/profile.py"
SP = "/venv/lib/python3.12/site-packages"

PYTHON = "\n".join([
    f"<module> ({P}:300);_tperf_phase_load ({P}:40);encode ({SP}/tokenizers/implementations/base.py:10) 30",
    f"<module> ({P}:300);_tperf_phase_generations ({P}:50);generate ({SP}/transformers/generation/utils.py:2000) 60",
])  # fmt: skip
# the native load pass: the encode reaches the Rust library
NATIVE = f"<module> ({P}:300);_tperf_phase_load ({P}:40);encode_batch (tokenizers.abi3.so) 20"


def marks(*points):
    return {"marks": [{"name": n, "time_ms": t} for n, t in points]}


def test_native_load_pass_replaces_the_load_phase_only(tmp_path):
    a = profile.parse_args(["--model-id", "m", "--out", str(tmp_path), "--python-native-load"])
    (tmp_path / "python.folded").write_text(PYTHON)
    (tmp_path / "python-load.folded").write_text(NATIVE)
    python_pass = marks(("start", 0), ("loaded", 1500), ("first generation", 3000), ("generations", 5000))
    profile.write_python_summary(a, python_pass, marks(("start", 0), ("loaded", 3300)))
    summary = json.loads((tmp_path / "python_summary.json").read_text())
    groups = {g["name"]: g for g in summary["groups"]}
    assert summary["native_load"] is True and summary["native"] is False
    assert groups["load"]["native"] is True and groups["load"]["wall_seconds"] == 3.3
    assert "tokenizers (Rust)" in groups["load"]["by_area"]
    # the generation phases keep the python pass, sampled without pausing
    assert "native" not in groups["generations"]
    assert groups["generations"]["wall_seconds"] == 2.0


def test_without_the_native_load_pass_the_summary_is_unchanged(tmp_path):
    a = profile.parse_args(["--model-id", "m", "--out", str(tmp_path)])
    (tmp_path / "python.folded").write_text(PYTHON)
    profile.write_python_summary(a, marks(("start", 0), ("loaded", 1500)))
    summary = json.loads((tmp_path / "python_summary.json").read_text())
    assert "native_load" not in summary
    assert not any(g.get("native") for g in summary["groups"])
