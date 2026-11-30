import json

from tperf.common.record import processor_ab_rows, scenario_rows, series_key, world_size
from tperf.harness.framework.benchmark_config import BenchmarkConfig


def harness_result(run_dir, config: dict) -> None:
    entry = {
        "config": {"batch_size": 1, "num_tokens_to_generate": 4, "sequence_length": 8, "warmup_iterations": 1,
                   "measurement_iterations": 2, "name": "n", **config},
        "measurements": {"e2e_latency": [0.1, 0.2]},
        "metadata": {"success": True},
    }  # fmt: skip
    (run_dir / f"x_benchmark_{len(list(run_dir.glob('*_benchmark_*')))}.json").write_text(json.dumps({"k": entry}))


def manifest(run_dir, bench_args: str) -> None:
    (run_dir / "manifest.json").write_text(json.dumps({"model_id": "m", "instance_type": "g5.12xlarge",
        "gpu_name": "A10G", "sm_clock_mhz": 1710, "bench_args": bench_args}))  # fmt: skip


def test_world_size():
    assert world_size("-n 64 --enable-tp --nproc-per-node 2") == 2
    assert world_size("-n 64") == 1 and world_size(None) == 1


def test_a_pipeline_row_under_enable_tp_is_not_tensor_parallel(tmp_path):
    manifest(tmp_path, "-n 64 --config-file tp.jsonl --enable-tp --nproc-per-node 2")
    harness_result(tmp_path, {"tp_plan": "auto"})
    harness_result(tmp_path, {"tp_plan": "auto", "pp_size": 2})
    tp, pp = scenario_rows(tmp_path)
    assert (tp["tp"], tp["pp_size"]) == (True, 1)
    assert (pp["tp"], pp["pp_size"]) == (False, 2)
    assert tp["series_key"] != pp["series_key"]


def test_one_gpu_series_keys_are_unchanged():
    row = {"model_id": "m", "scenario": "s", "instance_type": "i", "gpu_name": "g", "sm_clock_mhz": 1}
    assert series_key(row) == series_key(row | {"pp_size": 1, "tp": False})


def test_processor_results_read_as_harness_rows(tmp_path):
    (tmp_path / "processors").mkdir()
    result = {"name": "qwen-images", "config": {"model": "Qwen/VL", "batch": 8}, "success": True,
              "samples_s": [0.010, 0.012, 0.011], "load_s": 1.5}  # fmt: skip
    (tmp_path / "processors" / "processor_qwen-images.json").write_text(json.dumps(result))
    (row,) = processor_ab_rows(
        {"model_id": "x", "ab_side": "base", "instance_type": "i", "gpu_name": "g", "sm_clock_mhz": 1}, tmp_path
    )
    assert row["scenario"] == "processors:qwen-images" and row["model_id"] == "Qwen/VL"
    assert abs(row["e2e_ms_median"] - 11.0) < 1e-9 and row["n_samples"] == 3 and row["success"]


def test_distributed_config_splits_the_world_into_pipeline_and_tensor_parallel(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    both = BenchmarkConfig(tp_plan="auto", pp_size=2, skip_validity_check=True).distributed_config
    assert (both.tp_size, both.pp_size) == (2, 2)
    monkeypatch.setenv("WORLD_SIZE", "2")
    pp = BenchmarkConfig(tp_plan="auto", pp_size=2, skip_validity_check=True).distributed_config
    assert (pp.tp_size, pp.pp_size) == (1, 2)
    only_pp = BenchmarkConfig(pp_size=2, skip_validity_check=True).distributed_config
    assert (only_pp.tp_size, only_pp.pp_size) == (1, 2)
    assert BenchmarkConfig(skip_validity_check=True).distributed_config is None


def test_pp_size_leaves_one_stage_configs_unchanged():
    one = BenchmarkConfig(skip_validity_check=True)
    assert "pp_size" not in one.to_dict() and "pp" not in one.name
    two = BenchmarkConfig(pp_size=2, skip_validity_check=True)
    assert two.to_dict()["pp_size"] == 2 and two.name.endswith("no_tp-pp2")
    assert BenchmarkConfig.from_dict(two.to_dict()).pp_size == 2
