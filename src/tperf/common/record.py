"""Record harness runs and publish them to a Hugging Face dataset for performance tracking.

Runs on the bench host, outside the measured window: `manifest` before a run, `publish` after.

    # before the run: capture the environment (software, hardware, clocks, git identity)
    python -m tperf.common.record manifest --out RUN_DIR/manifest.json --gpu 0 --cpus 1-8 --numa-node 0 \
        --model meta-llama/Llama-2-7b-hf --bench-args "-w 5 -i 30 ..." --group G --run 1 --label L

    # after the runs: one row per (run, scenario) -> Parquet, plus the raw files, uploaded to the dataset
    python -m tperf.common.record publish RUN_DIR [RUN_DIR ...] --repo user/transformers-perf [--dry-run]

A run directory holds manifest.json, probe.json (tperf.common.noise_probe) and the harness result files.

    # tperf.processors.bench runs (one directory per run, processor_*.json): one row per (run, scenario) -> processors/
    python -m tperf.common.record publish-processors RUN_DIR [RUN_DIR ...] --repo R --group G --label L --gpu 0 --cpus 1-8

Identity of a run (all optional, for comparing main with a PR): BENCH_SOURCE (main|pr|manual, default manual),
BENCH_PR (PR number), BENCH_BRANCH (default: the checkout's branch), and for side-by-side runs BENCH_AB_ID,
BENCH_AB_SIDE (base|head) and BENCH_AB_ROUND. TRANSFORMERS_DIR is the checkout under test (git identity).
"""

from __future__ import annotations


import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 3  # 3: tokenize time/throughput columns; 2: startup_* memory and disk columns
TRANSFORMERS_DIR = os.environ.get("TRANSFORMERS_DIR", "/opt/bench/transformers")


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def instance_type() -> str:
    """TPERF_INSTANCE_TYPE if set (a CI job container cannot reach the metadata service), else the EC2 instance type
    via IMDSv2, empty elsewhere. It keys the series and names the dashboard's bench box that ran them."""
    if os.environ.get("TPERF_INSTANCE_TYPE"):
        return os.environ["TPERF_INSTANCE_TYPE"]
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type", headers={"X-aws-ec2-metadata-token": token}
        )
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except OSError:
        return ""


def gpu_info(index: int) -> dict:
    import pynvml

    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        return {
            "gpu_name": pynvml.nvmlDeviceGetName(h),
            "driver_version": pynvml.nvmlSystemGetDriverVersion(),
            # Idle clocks: with clocks locked (tperf/host/prepare.py), these are the locked values
            "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
            "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
            "gpu_temp_c_before": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
        }
    finally:
        pynvml.nvmlShutdown()


def package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def transformers_version() -> str:
    """Version of the transformers that is imported (an A/B side selects its checkout with PYTHONPATH)."""
    try:
        import transformers

        return transformers.__version__
    except ImportError:
        return ""


def cmd_manifest(a: argparse.Namespace) -> None:
    import torch

    git = sh("git", "-C", TRANSFORMERS_DIR, "log", "-1", "--format=%H%n%cI%n%s").split("\n") + ["", "", ""]
    branch = os.environ.get("BENCH_BRANCH") or sh("git", "-C", TRANSFORMERS_DIR, "rev-parse", "--abbrev-ref", "HEAD")
    sysctl = {k: Path(f"/proc/sys/kernel/{k}").read_text().strip() for k in ("numa_balancing", "randomize_va_space")}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{a.group}-run{a.run}",
        "group_id": a.group,
        "run_index": a.run,
        "label": a.label,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": os.environ.get("BENCH_SOURCE", "manual"),
        "pr_number": int(os.environ["BENCH_PR"]) if os.environ.get("BENCH_PR") else None,
        "branch": branch,
        "commit_id": git[0],
        "commit_date": git[1],
        "commit_subject": git[2],
        # Side-by-side runs (tperf ab): one A/B shares an id, each round runs both sides
        "ab_id": os.environ.get("BENCH_AB_ID") or None,
        "ab_side": os.environ.get("BENCH_AB_SIDE") or None,
        "ab_round": int(os.environ["BENCH_AB_ROUND"]) if os.environ.get("BENCH_AB_ROUND") else None,
        "model_id": a.model,
        "bench_args": a.bench_args,
        # harness version (tperf harness version): the last commit of this repository that changed it, -dirty if modified
        "harness_commit": os.environ.get("BENCH_HARNESS") or None,
        "instance_type": instance_type(),
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if "model name" in line
            ),
            "",
        ),
        "kernel": platform.release(),
        "gpu_index": a.gpu,
        "numa_node": a.numa_node,
        "cpus": a.cpus,
        **gpu_info(a.gpu),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda or "",
        "transformers_version": transformers_version(),
        "kernels_version": package_version("kernels"),
        # Rust extension versions: a regression in load or tokenize can be a dependency bump, not a transformers commit
        "safetensors_version": package_version("safetensors"),
        "tokenizers_version": package_version("tokenizers"),
        "numa_balancing": sysctl["numa_balancing"],
        "aslr": sysctl["randomize_va_space"],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(manifest, indent=2))


def stats(values: list[float], scale: float) -> dict:
    """Median/mean/min/max/p90 (scaled) and coefficient of variation (%) of a measurement series."""
    if not values:
        return {}
    v = sorted(x * scale for x in values)
    mean = statistics.fmean(v)
    return {
        "median": statistics.median(v),
        "mean": mean,
        "min": v[0],
        "max": v[-1],
        "p90": v[min(len(v) - 1, round(0.9 * (len(v) - 1)))],
        "cov_pct": 100 * statistics.stdev(v) / mean if len(v) > 1 and mean else 0.0,
    }


def split_itl(timestamps: list | None) -> tuple[list[float], list[float]]:
    """Inter-token latency over the first and second half of the generated tokens, per iteration (seconds).

    Needs the per-token timestamps (harness saves them unsummarized).
    Averaged over the requests of a batch. Choose the workload so the change of interest falls between the halves,
    e.g. a sliding window filling at the middle of the generation."""
    first, second = [], []
    for iteration in timestamps or []:
        h1, h2 = [], []
        for ts in iteration:
            n, mid = len(ts), len(ts) // 2
            if n >= 4:
                h1.append((ts[mid - 1] - ts[0]) / (mid - 1))
                h2.append((ts[-1] - ts[mid]) / (n - 1 - mid))
        if h1:
            first.append(statistics.fmean(h1))
            second.append(statistics.fmean(h2))
    return first, second


COMPILE_PHASES = ("first_generate", "warmup", "measurement")
COMPILE_COUNTERS = ("compiled_graphs", "graph_breaks", "fxgraph_cache_hits", "fxgraph_cache_misses")
# Memory and disk, read at phase boundaries (tperf.harness.framework.memory_metrics); all in MB but the retry counts
MEMORY_PHASES = ("first_generate", "measurement")
MEMORY_PHASE_COLUMNS = ("working_set_mb", "peak_reserved_mb", "alloc_retries")
MEMORY_COLUMNS = (
    *("load_host_peak_rss_mb", "load_host_rss_anon_mb", "load_host_rss_file_mb", "load_disk_read_mb"),
    *("load_file_read_mb", "load_device_allocated_mb", "weights_mb", "weights_buffers_mb", "weights_dtypes"),
    *(f"{phase}_{column}" for phase in MEMORY_PHASES for column in MEMORY_PHASE_COLUMNS),
    *("generate_host_peak_rss_mb", "process_gpu_mb", "non_torch_gpu_mb"),
    "host_syncs_per_token",  # one untimed generation in sync debug mode (tperf.memory.device)
)
STARTUP_COLUMNS = [
    "startup_load_time_s",
    "startup_tokenize_ms",
    "startup_tokenize_tokens_per_s",
    "startup_first_generate_ms",
    "startup_warmup_first_ms",
    "startup_warmup_last_ms",
    "startup_first_generate_peak_memory_mb",
    "startup_measurement_peak_memory_mb",
    *(f"startup_{phase}_{counter}" for phase in COMPILE_PHASES for counter in COMPILE_COUNTERS),
    *(f"startup_{column}" for column in MEMORY_COLUMNS),
]


def flat_startup(startup: dict) -> dict:
    """Startup metrics saved by harness: load time, cold first generation,
    warmup latencies, torch.compile counters per phase, peak memory, memory and disk per phase."""
    if not startup:
        return {}
    ms = lambda x: x * 1e3 if x is not None else None  # noqa: E731
    warmup = startup.get("warmup_latencies") or []
    row = {
        "startup_load_time_s": startup.get("load_time"),
        "startup_tokenize_ms": ms(startup.get("tokenize_time")),
        "startup_tokenize_tokens_per_s": (
            startup["tokenize_tokens"] / startup["tokenize_time"]
            if startup.get("tokenize_tokens") and startup.get("tokenize_time")
            else None
        ),
        "startup_first_generate_ms": ms(startup.get("first_generate_latency")),
        "startup_warmup_first_ms": ms(warmup[0]) if warmup else None,
        "startup_warmup_last_ms": ms(warmup[-1]) if warmup else None,
        "startup_first_generate_peak_memory_mb": startup.get("first_generate_peak_memory_mb"),
        "startup_measurement_peak_memory_mb": startup.get("measurement_peak_memory_mb"),
    }
    for phase in COMPILE_PHASES:
        for counter in COMPILE_COUNTERS:
            row[f"startup_{phase}_{counter}"] = startup.get(f"{phase}_{counter}")
    for column in MEMORY_COLUMNS:
        row[f"startup_{column}"] = startup.get(column)
    return row


def flat_probe(probe: dict) -> dict:
    cpu, gpu = probe.get("cpu", {}), probe.get("gpu", {})
    throttle = gpu.get("throttle_ms", {})
    return {
        "probe_exit_code": probe.get("exit_code"),
        "probe_elapsed_s": probe.get("elapsed_s"),
        "probe_command_cpu_s": cpu.get("command_cpu_s"),
        "probe_foreign_cpu_s": cpu.get("foreign_cpu_s"),
        "probe_runqueue_wait_ms": cpu.get("runqueue_wait_ms"),
        "probe_voluntary_ctx_switches": cpu.get("voluntary_ctx_switches"),
        "probe_involuntary_ctx_switches": cpu.get("involuntary_ctx_switches"),
        "probe_interrupts_on_cpus": cpu.get("interrupts_on_cpus"),
        "probe_gpu_util_mean_pct": gpu.get("util_mean_pct"),
        "probe_gpu_avg_power_w": gpu.get("avg_power_w"),
        "probe_power_throttle_ms": throttle.get("power"),
        "probe_thermal_throttle_ms": throttle.get("thermal"),
    }


def series_key(row: dict) -> str:
    """Series of comparable measurements: same workload on the same hardware and clocks. Software versions (commit,
    torch, driver) are what the dashboard tracks within a series. Tensor parallel rows get their own series: the harness
    names a scenario before `--enable-tp` sets its plan, so a TP run carries the same `..._no_tp` name as the one-GPU
    run of that scenario (one-GPU keys are unchanged)."""
    key = [row[k] for k in ("model_id", "scenario", "instance_type", "gpu_name", "sm_clock_mhz")]
    if row.get("tp"):
        key.append("tp")
    if (row.get("pp_size") or 1) > 1:  # PP scenario names already differ; this keeps a PP row out of a TP series
        key.append(f"pp{row['pp_size']}")
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def world_size(bench_args: str | None) -> int:
    """The torchrun size a run had: `tperf ab` and the daily run record `--nproc-per-node N` in bench_args."""
    m = re.search(r"--nproc-per-node[ =](\d+)", bench_args or "")
    return int(m.group(1)) if m else 1


def processor_ab_rows(manifest: dict, run_dir: Path) -> list[dict]:
    """A `tperf ab` side run with PROCESSORS: each tperf.processors.bench scenario as one harness-shaped row, its
    per-call times as the e2e samples, so `tperf ab compare` (and a PR bench's e2e verdict) reads it like a generation
    scenario. The scenario is named `processors:<name>`."""
    rows = []
    for f in sorted(run_dir.glob("processors/processor_*.json")):
        r = json.loads(f.read_text())
        samples = r.get("samples_s") or []
        row = {
            **manifest,
            "model_id": r["config"].get("model") or manifest.get("model_id"),
            "scenario": f"processors:{r['name']}",
            "attn_implementation": None,
            "compile_mode": None,
            "kernelize": False,
            "continuous_batching": False,
            "tp": False,
            "pp_size": 1,
            "batch_size": r["config"].get("batch"),
            "sequence_length": None,
            "num_tokens_to_generate": None,
            "warmup_iterations": None,
            "measurement_iterations": len(samples),
            "success": bool(r.get("success") and samples),
            "n_samples": len(samples),
            "startup_load_time_s": r.get("load_s"),
        }
        for stat, value in stats(samples, 1e3).items():
            row[f"e2e_ms_{stat}"] = value
        row["series_key"] = series_key(row)
        rows.append(row)
    return rows


def serve_row(manifest: dict, results: dict) -> dict:
    """A `tperf.serve.bench` run (results.json) as one row: every measured request of every turn is a sample, so the
    row's ttft / itl / e2e / tokens_per_s statistics read like the harness's, and `tperf ab` compares them the same way.
    The scenario is named `serve:<name>`."""
    a = results.get("args") or {}
    turns = results.get("turns") or []
    attn = re.search(r"--attn-implementation[ =](\S+)", a.get("server_args") or "")
    row = {
        **manifest,
        "scenario": f"serve:{results.get('scenario') or 'custom'}",
        "attn_implementation": attn.group(1) if attn else None,
        "compile_mode": "default" if "--compile" in (a.get("server_args") or "").split() else None,
        "kernelize": False,
        "continuous_batching": "--continuous-batching" in (a.get("server_args") or "").split(),
        "tp": False,
        "pp_size": 1,
        "batch_size": a.get("concurrency"),
        "sequence_length": a.get("system_tokens"),
        "num_tokens_to_generate": a.get("max_tokens"),
        "warmup_iterations": a.get("warmup"),
        "measurement_iterations": len(turns),
        "success": not results.get("error") and bool(turns),
        "n_samples": len(turns),
        "startup_load_time_s": results.get("startup_s"),
    }
    for name, values, scale in (
        ("e2e_ms", [t["e2e_s"] for t in turns], 1e3),
        ("ttft_ms", [t["ttft_s"] for t in turns], 1e3),
        ("itl_ms", [t["itl_ms"] for t in turns if t.get("itl_ms") is not None], 1.0),
        ("tokens_per_s", [t["completion_tokens"] / t["e2e_s"] for t in turns if t["e2e_s"] > 0], 1.0),
    ):
        for stat, value in stats(values, scale).items():
            row[f"{name}_{stat}"] = value
    row["series_key"] = series_key(row)
    return row


def scenario_rows(run_dir: Path) -> list[dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    probe_path = run_dir / "probe.json"
    probe = flat_probe(json.loads(probe_path.read_text())) if probe_path.exists() else {}
    rows = []
    serve = run_dir / "serve" / "results.json"  # a `tperf ab` side run with SERVE
    if serve.exists():
        rows.append(serve_row(manifest, json.loads(serve.read_text())) | probe)
    rows += [row | probe for row in processor_ab_rows(manifest, run_dir)]
    world = world_size(manifest.get("bench_args"))
    for file in sorted(run_dir.rglob("*_benchmark_*.json")):
        for entry in json.loads(file.read_text()).values():
            config, meas, meta = entry["config"], entry["measurements"], entry["metadata"]
            e2e = meas.get("e2e_latency") or []
            tokens = config["batch_size"] * config["num_tokens_to_generate"]
            compile_kwargs = config.get("compile_kwargs") or {}
            row = {
                **manifest,
                "scenario": config["name"],
                "attn_implementation": config.get("attn_implementation"),
                "compile_mode": compile_kwargs.get("mode") if compile_kwargs else None,
                "kernelize": bool(config.get("kernelize")),
                "continuous_batching": bool(config.get("continuous_batching")),
                # `--enable-tp` gives every scenario a plan; with pp_size == world there is no rank left to shard over
                "tp": bool(config.get("tp_plan")) and world // (config.get("pp_size") or 1) > 1,
                "pp_size": config.get("pp_size") or 1,
                "batch_size": config["batch_size"],
                "sequence_length": config["sequence_length"],
                "num_tokens_to_generate": config["num_tokens_to_generate"],
                "warmup_iterations": config["warmup_iterations"],
                "measurement_iterations": config["measurement_iterations"],
                "success": bool(meta.get("success", True) and e2e),
                "n_samples": len(e2e),
            }
            itl_halves = split_itl(meas.get("timestamps"))
            for name, values, scale in (
                ("itl_first_half_ms", itl_halves[0], 1e3),
                ("itl_second_half_ms", itl_halves[1], 1e3),
                ("e2e_ms", e2e, 1e3),
                ("ttft_ms", meas.get("time_to_first_token") or [], 1e3),
                ("itl_ms", meas.get("inter_token_latency") or [], 1e3),
                ("tokens_per_s", [tokens / x for x in e2e if x > 0], 1.0),
            ):
                for stat, value in stats(values, scale).items():
                    row[f"{name}_{stat}"] = value
            row.update(flat_startup(meas.get("startup") or {}))
            row["series_key"] = series_key(row)
            rows.append(row | probe)
    return rows


METRIC_COLUMNS = [
    f"{name}_{stat}"
    for name in ("e2e_ms", "ttft_ms", "itl_ms", "itl_first_half_ms", "itl_second_half_ms", "tokens_per_s")
    for stat in ("median", "mean", "min", "max", "p90", "cov_pct")
]
# Every row has every column, in this order, whatever the scenario's outcome
COLUMNS = [
    *("schema_version", "run_id", "group_id", "run_index", "label", "started_at"),
    *("source", "pr_number", "branch", "commit_id", "commit_date", "commit_subject", "ab_id", "ab_side", "ab_round"),
    *("model_id", "bench_args", "harness_commit", "scenario", "attn_implementation", "compile_mode", "kernelize"),
    *("continuous_batching", "tp", "pp_size", "batch_size", "sequence_length", "num_tokens_to_generate"),
    *("warmup_iterations", "measurement_iterations", "success", "n_samples"),
    *METRIC_COLUMNS,
    *STARTUP_COLUMNS,
    "series_key",
    *("instance_type", "cpu_model", "kernel", "gpu_index", "numa_node", "cpus", "gpu_name"),
    *("driver_version", "sm_clock_mhz", "mem_clock_mhz", "power_limit_w", "gpu_temp_c_before"),
    *("python_version", "torch_version", "torch_cuda", "transformers_version", "kernels_version"),
    *("safetensors_version", "tokenizers_version"),
    *("numa_balancing", "aslr"),
    *flat_probe({}).keys(),
]


def null_column_type(name: str):
    import pyarrow as pa

    if name.endswith((*COMPILE_COUNTERS, "alloc_retries")):
        return pa.int64()
    if name == "startup_weights_dtypes":
        return pa.string()
    if name in METRIC_COLUMNS or name.startswith(("probe_", "startup_")):
        return pa.float64()
    return pa.int64() if name in ("pr_number", "ab_round") else pa.string()


def cmd_publish(a: argparse.Namespace) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    run_dirs = [Path(d) for d in a.run_dirs]
    rows = [row for d in run_dirs for row in scenario_rows(d)]
    if not rows:
        sys.exit("no scenarios found")
    unknown = {k for r in rows for k in r} - set(COLUMNS)
    if unknown:
        sys.exit(f"columns missing from COLUMNS: {sorted(unknown)}")
    for r in rows:
        status = "ok" if r["success"] else "FAILED"
        print(
            f"{r['run_id']}  {r['scenario'][:70]:<70} {status:>6}  e2e {r.get('e2e_ms_median', float('nan')):9.2f} ms"
        )
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    operations = []
    for d in run_dirs:
        run_id = json.loads((d / "manifest.json").read_text())["run_id"]
        month = run_id[:4] + "-" + run_id[4:6]
        run_rows = [r for r in rows if r["run_id"] == run_id]
        table = pa.Table.from_pydict({c: [r.get(c) for r in run_rows] for c in COLUMNS})
        # Columns that are null in every row (e.g. metrics of a run where all scenarios failed) get their real type, so
        # files can be read together
        table = table.cast(
            pa.schema(
                pa.field(f.name, null_column_type(f.name)) if pa.types.is_null(f.type) else f for f in table.schema
            )
        )
        local = d / "rows.parquet"
        pq.write_table(table, local)
        operations.append(CommitOperationAdd(f"data/{month}/{run_id}.parquet", str(local)))
        for f in sorted(p for p in d.rglob("*") if p.is_file() and p.name != "rows.parquet"):
            operations.append(CommitOperationAdd(f"raw/{month}/{run_id}/{f.relative_to(d)}", str(f)))
    commit = api.create_commit(
        a.repo,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Add {len(run_dirs)} run(s): {rows[0]['group_id']}",
    )
    print(f"published {len(rows)} rows from {len(run_dirs)} run(s): {commit.commit_url}")


PROCESSOR_CONFIG = ("model", "inputs", "batch", "backend", "component", "stage", "threads")
PROCESSOR_COLUMNS = [
    *("group_id", "run_id", "run", "label", "source", "started_at", "name"),
    *("commit_id", "commit_subject", "branch"),
    *PROCESSOR_CONFIG,
    *("success", "error", "median_ms", "min_ms", "max_ms", "cov_pct", "samples_ms"),
    *("load_s", "first_call_s", "model_load_s", "output_sha256", "output_shapes", "syncs", "sync_sources", "features"),
    *("image_processor_class", "instance_type", "cpu_model", "cpus", "gpu_name", "driver_version"),
    *("python_version", "torch_version", "transformers_version", "torchvision_version", "pillow_version"),
]


def processor_rows(run_dir: Path, a: argparse.Namespace, env: dict) -> list[dict]:
    rows = []
    for f in sorted(run_dir.glob("processor_*.json")):
        r = json.loads(f.read_text())
        samples = [1e3 * s for s in r.get("samples_s", [])]
        row = {
            **env,
            "group_id": a.group,
            "run": int(run_dir.name.removeprefix("run")) if run_dir.name.startswith("run") else None,
            "run_id": f"{a.group}-{run_dir.name}",
            "label": a.label,
            "started_at": r.get("started_at"),
            "name": r["name"],
            **{k: r["config"].get(k) for k in PROCESSOR_CONFIG},
            "success": r["success"],
            "error": r.get("error"),
            "load_s": r.get("load_s"),
            "first_call_s": r.get("first_call_s"),
            "model_load_s": r.get("model_load_s"),
            "image_processor_class": r.get("image_processor_class"),
            "output_sha256": (r.get("output") or {}).get("sha256"),
            "output_shapes": json.dumps((r.get("output") or {}).get("shapes")) if r.get("output") else None,
            "features": json.dumps(r["features"]) if "features" in r else None,
            "syncs": r["syncs"]["count"] if "syncs" in r else None,
            "sync_sources": json.dumps(r["syncs"]["sources"]) if "syncs" in r else None,
            "samples_ms": samples or None,
        }
        if samples:
            row.update(
                median_ms=statistics.median(samples),
                min_ms=min(samples),
                max_ms=max(samples),
                cov_pct=100 * statistics.stdev(samples) / statistics.mean(samples) if len(samples) > 1 else 0.0,
            )
        rows.append(row)
    return rows


def cmd_publish_processors(a: argparse.Namespace) -> None:
    """tperf.processors.bench runs of one group -> processors/<month>/<group>.parquet and the raw files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    git = lambda *args: sh("git", "-C", TRANSFORMERS_DIR, *args)  # noqa: E731
    env = {
        "source": os.environ.get("BENCH_SOURCE", "manual"),
        "commit_id": git("rev-parse", "HEAD"),
        "commit_subject": git("log", "-1", "--format=%s"),
        "branch": os.environ.get("BENCH_BRANCH", ""),
        "instance_type": instance_type(),
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "",
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        "cpus": a.cpus,
        "python_version": platform.python_version(),
        "torch_version": package_version("torch"),
        "transformers_version": transformers_version(),
        "torchvision_version": package_version("torchvision"),
        "pillow_version": package_version("pillow"),
    }
    if a.gpu is not None:
        g = gpu_info(a.gpu)
        env.update(gpu_name=g["gpu_name"], driver_version=g["driver_version"])
    run_dirs = [Path(d) for d in a.run_dirs]
    rows = [row for d in run_dirs for row in processor_rows(d, a, env)]
    if not rows:
        sys.exit("no processor results found")
    for r in rows:
        ms = f"{r['median_ms']:9.2f} ms" if r.get("median_ms") is not None else "FAILED"
        print(f"{r['run_id']}  {r['name'][:80]:<80} {ms}")
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    types = {
        "run": pa.int64(),
        "batch": pa.int64(),
        "threads": pa.int64(),
        "syncs": pa.int64(),
        "success": pa.bool_(),
        "samples_ms": pa.list_(pa.float64()),
    }
    floats = ("median_ms", "min_ms", "max_ms", "cov_pct", "load_s", "first_call_s", "model_load_s")
    schema = pa.schema(
        pa.field(c, types.get(c, pa.float64() if c in floats else pa.string())) for c in PROCESSOR_COLUMNS
    )
    table = pa.Table.from_pydict({c: [r.get(c) for r in rows] for c in PROCESSOR_COLUMNS}, schema=schema)
    month = a.group[:4] + "-" + a.group[4:6]
    local = run_dirs[0].parent / "processor-rows.parquet"
    pq.write_table(table, local)
    operations = [CommitOperationAdd(f"processors/{month}/{a.group}.parquet", str(local))]
    for d in run_dirs:
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            operations.append(CommitOperationAdd(f"raw/{month}/{a.group}/{d.name}/{f.relative_to(d)}", str(f)))
    api = HfApi()
    commit = api.create_commit(
        a.repo, repo_type="dataset", operations=operations, commit_message=f"Add processor runs: {a.group}"
    )
    print(f"published {len(rows)} processor rows from {len(run_dirs)} run(s): {commit.commit_url}")


RUSTLIB_CONFIG = ("bench", "mode", "batch_size", "seq_len", "loader", "size_mb", "cache", "tokenizer")
RUSTLIB_COLUMNS = [
    *("group_id", "run_id", "run", "label", "source", "started_at", "name"),
    *("commit_id", "commit_subject", "branch"),
    *RUSTLIB_CONFIG,
    *("success", "error", "tokens", "median_ms", "min_ms", "max_ms", "cov_pct", "tokens_per_s", "mb_per_s"),
    *("tokenizers_version", "safetensors_version"),
    *("instance_type", "cpu_model", "cpus", "python_version", "torch_version", "transformers_version"),
]


def rustlib_rows(run_dir: Path, a: argparse.Namespace, env: dict) -> list[dict]:
    """One row per (run, scenario) from a `tperf rustlib run` directory's rustlib.jsonl."""
    f = run_dir / "rustlib.jsonl"
    if not f.exists():
        return []
    rows = []
    for r in (json.loads(line) for line in f.read_text().splitlines() if line.strip()):
        row = {
            **env,
            "group_id": a.group,
            "run": r.get("run"),
            "run_id": f"{a.group}-run{r.get('run')}",
            "label": a.label,
            "started_at": r.get("started_at"),
            "name": r["name"],
            "success": r.get("success"),
            "error": r.get("error"),
            **{k: r.get(k) for k in RUSTLIB_CONFIG},
            "tokens": r.get("tokens"),
            "tokens_per_s": r.get("tokens_per_s"),
            "mb_per_s": r.get("mb_per_s"),
            "tokenizers_version": r.get("tokenizers_version"),
            "safetensors_version": r.get("safetensors_version"),
        }
        if r.get("success") and r.get("median_s") is not None:
            row.update(
                median_ms=r["median_s"] * 1e3,
                min_ms=r["min_s"] * 1e3,
                max_ms=r["max_s"] * 1e3,
                cov_pct=r.get("cov_pct"),
            )
        rows.append(row)
    return rows


def cmd_publish_rustlib(a: argparse.Namespace) -> None:
    """tperf rustlib runs of one group -> rustlib/<month>/<group>.parquet and the raw files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    git = lambda *args: sh("git", "-C", TRANSFORMERS_DIR, *args)  # noqa: E731
    env = {
        "source": os.environ.get("BENCH_SOURCE", "manual"),
        "commit_id": git("rev-parse", "HEAD"),
        "commit_subject": git("log", "-1", "--format=%s"),
        "branch": os.environ.get("BENCH_BRANCH", ""),
        "instance_type": instance_type(),
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "",
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        "cpus": a.cpus,
        "python_version": platform.python_version(),
        "torch_version": package_version("torch"),
        "transformers_version": transformers_version(),
    }
    run_dirs = [Path(d) for d in a.run_dirs]
    rows = [row for d in run_dirs for row in rustlib_rows(d, a, env)]
    if not rows:
        sys.exit("no rustlib results found")
    for r in rows:
        ms = f"{r['median_ms']:9.3f} ms" if r.get("median_ms") is not None else "FAILED"
        print(f"{r['run_id']}  {r['name'][:60]:<60} {ms}")
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    types = {
        "run": pa.int64(),
        "batch_size": pa.int64(),
        "seq_len": pa.int64(),
        "tokens": pa.int64(),
        "success": pa.bool_(),
    }
    floats = ("median_ms", "min_ms", "max_ms", "cov_pct", "tokens_per_s", "mb_per_s", "size_mb")
    schema = pa.schema(
        pa.field(c, types.get(c, pa.float64() if c in floats else pa.string())) for c in RUSTLIB_COLUMNS
    )
    table = pa.Table.from_pydict({c: [r.get(c) for r in rows] for c in RUSTLIB_COLUMNS}, schema=schema)
    month = a.group[:4] + "-" + a.group[4:6]
    local = run_dirs[0].parent / "rustlib-rows.parquet"
    pq.write_table(table, local)
    operations = [CommitOperationAdd(f"rustlib/{month}/{a.group}.parquet", str(local))]
    for d in run_dirs:
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            operations.append(CommitOperationAdd(f"raw/{month}/{a.group}/{d.name}/{f.relative_to(d)}", str(f)))
    api = HfApi()
    commit = api.create_commit(
        a.repo, repo_type="dataset", operations=operations, commit_message=f"Add rustlib runs: {a.group}"
    )
    print(f"published {len(rows)} rustlib rows from {len(run_dirs)} run(s): {commit.commit_url}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--out", required=True)
    m.add_argument("--gpu", type=int, required=True)
    m.add_argument("--cpus", required=True)
    m.add_argument("--numa-node", type=int, required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--bench-args", required=True)
    m.add_argument("--group", required=True)
    m.add_argument("--run", type=int, required=True)
    m.add_argument("--label", default="")
    m.set_defaults(func=cmd_manifest)
    pub = sub.add_parser("publish")
    pub.add_argument("run_dirs", nargs="+")
    pub.add_argument("--repo", required=True)
    pub.add_argument("--dry-run", action="store_true")
    pub.set_defaults(func=cmd_publish)
    pp = sub.add_parser("publish-processors")
    pp.add_argument("run_dirs", nargs="+")
    pp.add_argument("--repo", required=True)
    pp.add_argument("--group", required=True, help="<UTC stamp YYYYmmdd-HHMMSS>-<label>")
    pp.add_argument("--label", required=True)
    pp.add_argument("--gpu", type=int, help="GPU of the encoder stages")
    pp.add_argument("--cpus", default="")
    pp.add_argument("--dry-run", action="store_true")
    pp.set_defaults(func=cmd_publish_processors)
    pr = sub.add_parser("publish-rustlib")
    pr.add_argument("run_dirs", nargs="+")
    pr.add_argument("--repo", required=True)
    pr.add_argument("--group", required=True, help="<UTC stamp YYYYmmdd-HHMMSS>-<label>")
    pr.add_argument("--label", required=True)
    pr.add_argument("--cpus", default="")
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(func=cmd_publish_rustlib)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
