import importlib


def test_gpu_captures_skip_the_profiles_own_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_CAPTURES", "sdpa:compiled flash_attention_2:compiled flash_attention_2:eager bad")
    daily = importlib.reload(importlib.import_module("tperf.daily.main"))
    scen = tmp_path / "s.jsonl"
    scen.write_text('# comment\n{"attn_implementation": "sdpa", "compile_kwargs": {}}\n')
    monkeypatch.setitem(daily.SUITES, "a", ("0", "m", "-b 1", None))  # profile: sdpa, eager
    monkeypatch.setitem(daily.SUITES, "b", ("0", "m", "-b 1", scen))  # profile: sdpa, compiled
    assert daily.gpu_captures("a") == [("sdpa", "compiled"), ("flash_attention_2", "compiled"),
                                       ("flash_attention_2", "eager")]  # fmt: skip
    assert daily.gpu_captures("b") == [("flash_attention_2", "compiled"), ("flash_attention_2", "eager")]
    assert daily.suite_shapes("-w 5 -i 10 -b 1 -s 128 -n 64") == ["-b", "1", "-s", "128", "-n", "64"]


def test_a_profile_with_a_failed_pass_is_published_when_its_report_was_written(monkeypatch, tmp_path):
    daily = importlib.reload(importlib.import_module("tperf.daily.main"))
    monkeypatch.setitem(daily.SUITES, "a", ("0", "m", "-b 1", None))
    monkeypatch.setitem(daily.SUITES, "b", ("0", "m", "-b 1", None))
    logged, published = [], []
    monkeypatch.setattr(daily, "log", logged.append)
    monkeypatch.setattr(daily, "last_line", lambda args, prefix="", **kw: published.append(args[-1]) or True)

    class Proc:  # "a": the host pass failed after the report was written; "b": nothing was written
        def __init__(self, args, **kw):
            self.suite = "a" if "/a/" in str(args) else "b"
            if self.suite == "a":
                (tmp_path / "a" / "memory" / "report.html").write_text("partial")

        def wait(self):
            return 1

    monkeypatch.setattr(daily.subprocess, "Popen", Proc)
    monkeypatch.setattr(daily, "slots", lambda suites, table: dict.fromkeys(suites, 0))  # no CPU layout lookups
    monkeypatch.setattr(daily, "node_of", lambda gpu: 0)
    monkeypatch.setattr(daily, "cpus_for", lambda node, slot: "1-6")
    monkeypatch.setattr(daily, "pin", lambda cpus, node: [])
    run = daily.Daily("20261216-000000")
    run.out = tmp_path
    run.run_memory_batch(["a", "b"])
    assert published == [f"20261216-000000-{daily.LABEL_PREFIX}-a"]
    assert any("memory profile of a is partial" in m for m in logged)
    assert any("memory profile of b failed" in m for m in logged)
