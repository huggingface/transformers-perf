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
