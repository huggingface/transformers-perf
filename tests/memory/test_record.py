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


def test_watched_recording_writes_when_asked(monkeypatch, tmp_path):
    """start_watched records until finish_watched asks: for a process that leaves without its cleanup (os._exit)."""
    events = []

    @contextlib.contextmanager
    def fake_recording(kind, out):
        events.append(("start", kind))
        yield
        (out / "gpu_summary.json").write_text("{}")
        events.append(("written", kind))

    monkeypatch.setattr(record, "recording", fake_recording)
    monkeypatch.setattr(record, "POLL_S", 0.01)
    record.start_watched("gpu", tmp_path, process="model")
    assert events == [("start", "gpu")]  # nothing written until asked
    info = record.finish_watched(tmp_path, timeout=10)
    assert events == [("start", "gpu"), ("written", "gpu")] and (tmp_path / "gpu_summary.json").is_file()
    assert info["kind"] == "gpu" and info["process"] == "model" and "error" not in info


def test_watched_recording_reports_failures(monkeypatch, tmp_path):
    assert record.finish_watched(tmp_path, timeout=1)["error"] == "no process started recording"

    @contextlib.contextmanager
    def failing(kind, out):
        yield
        raise OSError("disk full")

    monkeypatch.setattr(record, "recording", failing)
    monkeypatch.setattr(record, "POLL_S", 0.01)
    record.start_watched("host", tmp_path)
    assert record.finish_watched(tmp_path, timeout=10)["error"] == "OSError: disk full"
    # a process gone before writing (the server stopped, the model's process crashed): no waiting out the timeout
    (tmp_path / record.STARTED).write_text('{"kind": "gpu", "pid": 999999999, "process": "model"}')
    (tmp_path / record.DONE).unlink()
    (tmp_path / record.FAILED).unlink()
    assert "exited before writing" in record.finish_watched(tmp_path, timeout=10)["error"]
