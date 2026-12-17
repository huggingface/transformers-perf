import contextlib

import tperf.memory.record as record


def test_module_arguments_never_meet_the_wrapper(monkeypatch, tmp_path):
    seen = {}

    @contextlib.contextmanager
    def fake_recording(kind, out):
        seen["recording"] = (kind, out)
        yield

    def fake_run_module(name, run_name, alter_sys):
        import sys

        seen["module"], seen["argv"] = name, list(sys.argv)

    monkeypatch.setattr(record, "recording", fake_recording)
    monkeypatch.setattr(record.runpy, "run_module", fake_run_module)
    record.main(["--record", "host", "--out", str(tmp_path), "-m", "tperf.processors.bench", "--out", "x", "-m", "y"])
    assert seen["recording"] == ("host", tmp_path)
    assert seen["module"] == "tperf.processors.bench"
    assert seen["argv"] == ["tperf.processors.bench", "--out", "x", "-m", "y"]
