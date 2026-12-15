from tperf.dashboard.build import bisect_job

ROW = {
    "bench_args": "-w 5 -i 6 -b 1 -s 448 -n 128 --config-file /opt/bench/daily/scenarios/sliding-window.jsonl",
    "attn_implementation": "flash_attention_2",
    "compile_mode": None,
    "continuous_batching": False,
    "kernelize": False,
    "tp": None,
    "scenario": "w5_i6-unmonitored-b1_s448_n128-flash_attention_2-uncompiled-unkernelized-generate-no_tp",
}


def test_one_scenario_of_a_config_file_suite():
    assert bisect_job(ROW) == {"bench_args": "-w 5 -i 6 -b 1 -s 448 -n 128",
                               "config": {"attn_implementation": "flash_attention_2"}}  # fmt: skip


def test_one_scenario_of_a_level_suite():
    row = ROW | {"bench_args": "-w 5 -i 10 -b 1 -s 128 -n 64 --level 1", "attn_implementation": "flash_attention_2",
                 "continuous_batching": True, "compile_mode": "reduce-overhead"}  # fmt: skip
    assert bisect_job(row) == {
        "bench_args": "-w 5 -i 10 -b 1 -s 128 -n 64",
        "config": {"attn_implementation": "flash_attention_2", "compile_kwargs": {"mode": "reduce-overhead"},
                   "continuous_batching": True},
    }  # fmt: skip


def test_what_the_bisect_cannot_rerun():
    assert bisect_job(ROW | {"bench_args": None}) is None


def test_a_tensor_parallel_scenario_reruns_under_torchrun():
    row = ROW | {"tp": True, "bench_args": "-w 5 -i 10 -b 1 -s 128 -n 64 --config-file /x/tp.jsonl --enable-tp "
                 "--nproc-per-node 2", "attn_implementation": "sdpa"}  # fmt: skip
    assert bisect_job(row) == {"bench_args": "-w 5 -i 10 -b 1 -s 128 -n 64", "config": {"attn_implementation": "sdpa"},
                               "bench": "parallel", "tp": 2}  # fmt: skip
    # published before the daily run recorded the torchrun size: its TP suite has two GPUs
    old = row | {"bench_args": "-w 5 -i 10 -b 1 -s 128 -n 64 --config-file /x/tp.jsonl"}
    assert bisect_job(old)["tp"] == 2


def test_a_pipeline_parallel_scenario_keeps_its_stages():
    row = ROW | {"tp": False, "pp_size": 2, "attn_implementation": "sdpa",
                 "bench_args": "-n 64 --config-file /x/tp.jsonl --enable-tp --nproc-per-node 2"}  # fmt: skip
    assert bisect_job(row) == {"bench_args": "-n 64", "config": {"attn_implementation": "sdpa", "pp_size": 2},
                               "bench": "parallel", "tp": 2}  # fmt: skip


def test_a_serve_scenario_reruns_by_name():
    assert bisect_job(ROW | {"scenario": "serve:chat"}) == {"serve": "chat", "bench": "serve"}


def serve_row(day: str, ttft: float, run: int) -> dict:
    return {"label": "daily-serve-gemma3-1b", "source": "main", "series_key": "serve-key", "group_id": f"{day}-serve",
            "started_at": f"{day}T03:{run:02d}:00", "success": True, "commit_id": "c" * 40, "model_id": "google/gemma-3-1b-it",
            "gpu_name": "NVIDIA A10G", "gpu_index": 4, "instance_type": "g5.48xlarge", "scenario": "serve:chat", "n_samples": 24,
            "num_tokens_to_generate": 64, "compile_mode": None, "continuous_batching": False,
            "ttft_ms_median": ttft, "e2e_ms_median": 900.0, "bench_args": "serve chat"}  # fmt: skip


def test_daily_serve_runs_are_a_serve_series():
    from tperf.dashboard.build import main_series

    rows = [serve_row("2026-11-26", 30.0 + i, i) for i in range(3)]
    (series,) = main_series(rows)
    assert series["group"] == "Serve" and series["bisect"] == {"serve": "chat", "bench": "serve"}
    assert series["instance_type"] == "g5.48xlarge"
    assert series["scenario"].startswith("transformers serve, chat")
    assert series["points"][0]["values"]["ttft"][0] == 31.0 and series["points"][0]["runs"] == 3


def test_the_daily_serve_suite_names_a_scenario_that_exists(monkeypatch):
    import importlib
    import json
    import os
    from pathlib import Path

    monkeypatch.setattr(os, "environ", dict(os.environ))  # the module sets the host's PYTHONPATH and HF_HOME
    daily = importlib.import_module("tperf.daily.main")
    names = [json.loads(line)["name"] for line in Path("scenarios/serve-multiturn.jsonl").read_text().splitlines()
             if line.startswith("{")]  # fmt: skip
    for gpu, model, name in daily.SERVE_SUITES.values():
        assert name in names and gpu not in {g for g, *_ in daily.SUITES.values()} - {"4"}


def generate_row(label: str, tp: bool, day: str, e2e: float) -> dict:
    from tperf.common.record import series_key

    row = ROW | {"label": label, "source": "main", "group_id": f"{day}-{label}", "started_at": f"{day}T03:00:00",
                 "success": True, "commit_id": "c" * 40, "model_id": "meta-llama/Llama-2-7b-hf",
                 "attn_implementation": "sdpa", "tp": tp, "gpu_name": "NVIDIA A10G", "gpu_index": 2 if tp else 0,
                 "instance_type": "g5.12xlarge", "sm_clock_mhz": 1500, "batch_size": 1, "sequence_length": 128,
                 "num_tokens_to_generate": 64, "e2e_ms_median": e2e,
                 "scenario": "w5_i10-unmonitored-b1_s128_n64-sdpa-uncompiled-unkernelized-generate-no_tp"}  # fmt: skip
    # As published before TP had its own key: the TP run carries its one-GPU twin's
    row["series_key"] = series_key(row | {"tp": False})
    return row


def test_a_tp_run_is_its_own_series_even_with_the_one_gpu_scenario_name():
    from tperf.common.record import series_key
    from tperf.dashboard.build import main_series

    one = generate_row("daily-llama2-7b", False, "2026-11-30", 2257.0)
    tp = generate_row("daily-llama2-7b-tp2", True, "2026-11-30", 2840.0)
    assert series_key(tp) != series_key(one) == one["series_key"]  # one-GPU keys did not move
    series = {s["suite"]: s for s in main_series([one, tp])}
    assert series["llama2-7b"]["points"][0]["values"]["e2e"][0] == 2257.0
    assert series["llama2-7b-tp2"]["points"][0]["values"]["e2e"][0] == 2840.0
    assert "tensor parallel" in series["llama2-7b-tp2"]["scenario"]
    assert "tensor parallel" not in series["llama2-7b"]["scenario"]


def test_two_boxes_running_the_daily_get_their_own_series_and_labels():
    from tperf.common.record import series_key
    from tperf.dashboard.build import hosts, main_series, rustlib_series

    vm = generate_row("daily-llama2-7b", False, "2026-12-16", 2277.0)
    runner = generate_row("daily-llama2-7b", False, "2026-12-16", 2273.0) | {"instance_type": "g5.8xlarge"}
    for r in (vm, runner):
        r["series_key"] = series_key(r)
    series = sorted(main_series([vm, runner]), key=lambda s: s["gpu"])
    assert [s["gpu"] for s in series] == ["NVIDIA A10G #0 · g5.12xlarge", "NVIDIA A10G #0 · g5.8xlarge"]
    assert (
        hosts([vm, runner])
        == "g5.12xlarge · NVIDIA A10G · SM clock 1500 MHz / g5.8xlarge · NVIDIA A10G · SM clock 1500 MHz"
    )

    rust = {"label": "daily-rustlib", "source": "main", "name": "tok-b1", "bench": "tokenize", "success": True,
            "started_at": "2026-12-16T04:00:00", "commit_id": "c" * 40, "tokens_per_s": 1.0e6, "cpu_model": "EPYC"}  # fmt: skip
    rows = [
        rust | {"group_id": "a", "instance_type": "g5.12xlarge"},
        rust | {"group_id": "b", "instance_type": "g5.8xlarge"},
    ]
    keys = sorted(s["key"] for s in rustlib_series(rows))
    assert keys == ["tok-b1 @ g5.12xlarge", "tok-b1 @ g5.8xlarge"]
