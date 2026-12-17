"""Build the transformers-perf dashboard from the dataset and publish it as a static HF Space.

Pages: index.html (overview), main.html (daily main series: generation, multimodal processors and encoders),
pr-<N>.html (every side-by-side run of PR N) and benchmark-changes.html (side-by-side runs of benchmark
changes on main, no PR).

The daily pages show only what runs every day: a series needs a point in the latest daily run, and a metric a value in
each of the series' points of the last DAILY_WINDOW daily runs (see `every_day`).

    tperf dashboard build --out /tmp/dash [--publish hf-internal-testing/transformers-perf-dashboard]

Runs on the bench host after each daily run. The pages are self-contained: the data is embedded at build time.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tperf.ab.compare import analyze
from tperf.common.record import series_key, world_size


HERE = Path(__file__).resolve().parent  # template.html

DATASET = "hf-internal-testing/transformers-perf"  # tperf deploy passes the configured one
# metric key -> (column prefix, label, unit, higher is better)
METRICS = {
    "e2e": ("e2e_ms", "End-to-end latency", "ms", False),
    "ttft": ("ttft_ms", "Time to first token", "ms", False),
    "itl": ("itl_ms", "Inter-token latency", "ms", False),
    "itl_h1": ("itl_first_half_ms", "ITL, first half of tokens", "ms", False),
    "itl_h2": ("itl_second_half_ms", "ITL, second half of tokens", "ms", False),
    "tps": ("tokens_per_s", "Throughput", "tok/s", True),
    "cold": ("startup_first_generate_ms", "First generation (cold start)", "ms", False),
    # tokenize: the fast (Rust) tokenizers encode, timed outside the generation window
    "tokenize": ("startup_tokenize_ms", "Tokenize (Rust tokenizers)", "ms", False),
    "tokenize_tps": ("startup_tokenize_tokens_per_s", "Tokenize throughput", "tok/s", True),
    "mem": ("startup_measurement_peak_memory_mb", "Peak memory", "MB", False),
    # Memory and disk, read at phase boundaries (tperf.harness.framework.memory_metrics; dataset card)
    "weights": ("startup_weights_mb", "Model tensors (weights + buffers)", "MB", False),
    "fp32": ("derived:fp32_mb", "Model tensors in float32", "MB", False),
    "gpu_ws": ("startup_measurement_working_set_mb", "GPU working set above the weights", "MB", False),
    "ws_token": ("derived:working_set_kb_per_token", "GPU working set per token", "KB/token", False),
    "reserved": ("startup_measurement_peak_reserved_mb", "GPU peak reserved (caching allocator)", "MB", False),
    "slack": ("derived:allocator_slack_mb", "Reserved but unused at the peak", "MB", False),
    "gpu_proc": ("startup_process_gpu_mb", "GPU memory of the process (NVML)", "MB", False),
    "non_torch": ("startup_non_torch_gpu_mb", "GPU memory outside torch's allocator", "MB", False),
    "retries": ("startup_measurement_alloc_retries", "Allocator retries (measurements)", "retries", False),
    "load_rss": ("startup_load_host_peak_rss_mb", "Host peak RSS while loading", "MB", False),
    "load_amp": ("derived:load_rss_per_weight", "Host peak RSS while loading ÷ model size", "×", False),
    "load_anon": ("startup_load_host_rss_anon_mb", "Host anonymous RSS after load (copies)", "MB", False),
    "gen_rss": ("startup_generate_host_peak_rss_mb", "Host peak RSS during generation", "MB", False),
    # Host waits on the GPU per generated token, from one untimed generation (tperf.memory.device)
    "syncs": ("startup_host_syncs_per_token", "Host syncs per token", "syncs/token", False),
}


def _dtype_mb(row: dict, dtype: str) -> float | None:
    """MB of one dtype in startup_weights_dtypes (`bfloat16:2048.0,float32:3.1`)."""
    text = row.get("startup_weights_dtypes")
    if not isinstance(text, str):
        return None
    sizes = dict(part.split(":", 1) for part in text.split(",") if ":" in part)
    return float(sizes.get(dtype, 0.0))


def _ratio(a, b, scale: float = 1.0):
    return a / b * scale if num(a) and num(b) and b > 0 else None


# derived:<name> metrics, computed from a row's columns
DERIVED = {
    "fp32_mb": lambda r: _dtype_mb(r, "float32"),
    "working_set_kb_per_token": lambda r: _ratio(
        r.get("startup_measurement_working_set_mb"),
        (r.get("batch_size") or 0) * ((r.get("sequence_length") or 0) + (r.get("num_tokens_to_generate") or 0)),
        1024,
    ),
    "allocator_slack_mb": lambda r: (
        r["startup_measurement_peak_reserved_mb"] - r["startup_measurement_peak_memory_mb"]
        if num(r.get("startup_measurement_peak_reserved_mb")) and num(r.get("startup_measurement_peak_memory_mb"))
        else None
    ),
    "load_rss_per_weight": lambda r: _ratio(r.get("startup_load_host_peak_rss_mb"), r.get("startup_weights_mb")),
}

# Processor and encoder series on main.html: metric key -> (label, unit, higher is better). Their cards always show
# "time", not the generation metric picked on the page
PROCESSOR_METRICS = {
    "time": ("Call time", "ms", False),
    "syncs": ("GPU→CPU syncs per call", "syncs", False),
}
# Rust library microbenchmarks (tperf rustlib run) on main.html: a tokenize series shows tokens/s, a safetensors series
# MB/s. These share the series_metrics map with the processor series.
RUSTLIB_METRICS = {
    "tok_s": ("Encode throughput", "tok/s", True),
    "mb_s": ("Load throughput", "MB/s", True),
}
DAILY_WINDOW = 7  # daily runs
MEMORY_DAYS = 14  # daily memory reports copied into the Space (memory/<group>/), the most recent first


def num(x) -> bool:
    return isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x))


def value(row: dict, prefix: str):
    """A run's value for a metric: the median over its iterations, the single startup value, or a derived value."""
    if prefix.startswith("derived:"):
        v = DERIVED[prefix.removeprefix("derived:")](row)
        return v if num(v) else None
    v = row.get(prefix if prefix.startswith("startup_") else f"{prefix}_median")
    return v if num(v) else None


def scenario_label(row: dict) -> str:
    # tperf ab with SERVE: a multi-turn chat on transformers serve
    if (row.get("scenario") or "").startswith("serve:"):
        extras = [x for x, on in (("compiled", row.get("compile_mode")), ("continuous batching",
                  row.get("continuous_batching"))) if on]  # fmt: skip
        return " · ".join([f"transformers serve, {row['scenario'][6:]}", *extras,
                           f"{row['n_samples']} requests of {row['num_tokens_to_generate']} tokens"])  # fmt: skip
    parts = [row.get("attn_implementation") or "?"]
    if row.get("compile_mode") is not None:
        parts.append("compiled")
    if "_guard_filter-" in (row.get("scenario") or ""):  # patches/guard-filter-scenarios.patch
        parts.append("guard filter")
    if row.get("kernelize"):
        parts.append("kernels")
    if row.get("continuous_batching"):
        parts.append("continuous batching")
    if row.get("tp"):
        parts.append("tensor parallel")
    if (row.get("pp_size") or 1) > 1:
        parts.append(f"pipeline parallel ({row['pp_size']} stages)")
    shape = f"b{row['batch_size']} · {row['sequence_length']}+{row['num_tokens_to_generate']} tokens"
    return " + ".join(parts) + " · " + shape


def load_rows(dataset: str, folder: str = "data") -> list[dict]:
    """Rows of the dataset's <folder>/<month>/*.parquet: data/ (harness), processors/ (tperf.processors.bench)."""
    import pyarrow.dataset as ds
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = fs.glob(f"datasets/{dataset}/{folder}/*/*.parquet")
    tables = [ds.dataset(f, filesystem=fs, format="parquet").to_table() for f in files]
    rows = []
    for t in tables:
        rows += t.to_pylist()
    return rows


def memory_reports(dataset: str) -> dict[str, str]:
    """Daily memory profiles in the dataset (tperf.memory.publish): group id -> its directory in the dataset."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    out = {}
    for path in fs.glob(f"datasets/{dataset}/memory/*/*/report.html"):
        directory = path.rsplit("/", 1)[0]
        out[directory.rsplit("/", 1)[1]] = directory.split(f"datasets/{dataset}/", 1)[1]
    return out


def link_memory_reports(series: list[dict], reports: dict[str, str]) -> list[str]:
    """Set point["memory"] (the report's path in the Space) on the points of the last MEMORY_DAYS days that have a
    report; returns the group ids to copy."""
    days = sorted({p["date"][:10] for s in series for p in s["points"]})[-MEMORY_DAYS:]
    linked = set()
    for s in series:
        for p in s["points"]:
            if p.get("group") in reports and p["date"][:10] in days:
                p["memory"] = f"memory/{p['group']}/report.html"
                linked.add(p["group"])
    return sorted(linked)


def time_reports(dataset: str) -> set[str]:
    """Group ids whose memory profile also wrote a time.html (the python + device time report)."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    return {path.rsplit("/", 2)[-2] for path in fs.glob(f"datasets/{dataset}/memory/*/*/time.html")}


def link_time_reports(series: list[dict], groups: set[str]) -> None:
    """Set point["time"] (the same group's time.html) on points of the last MEMORY_DAYS days whose group has one."""
    days = sorted({p["date"][:10] for s in series for p in s["points"]})[-MEMORY_DAYS:]
    for s in series:
        for p in s["points"]:
            if p.get("group") in groups and p["date"][:10] in days:
                p["time"] = f"memory/{p['group']}/time.html"


def _report_warning(profile: dict, kind: str) -> str | None:
    """A short warning reason for a report's profile.json, or None. Memory: a recorded error. Time: an error, or the
    device pass's 'GPU waits for Python' finding (tperf.memory.device.device_findings)."""
    if not profile:
        return None
    if profile.get("error"):
        return f"error: {str(profile['error'])[:80]}"
    if kind == "time":
        from tperf.memory.device import device_findings

        found, _ = device_findings(profile.get("device"))
        warn = next((f for f in found if f[0] == "warn"), None)
        if warn:
            return warn[1]
    return None


def annotate_report_warnings(series: list[dict], dataset: str) -> None:
    """Read the latest linked memory and time report per series and set point["memory_warn"] / point["time_warn"] to a
    short reason. Best-effort: a missing or unreadable profile.json is simply no warning."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    cache: dict[str, dict] = {}

    def profile_of(rel_report: str) -> dict:
        directory = rel_report.rsplit("/", 1)[0]
        if directory not in cache:
            try:
                cache[directory] = json.loads(fs.read_text(f"datasets/{dataset}/{directory}/profile.json"))
            except Exception:
                cache[directory] = {}
        return cache[directory]

    for s in series:
        for key, warn_key in (("memory", "memory_warn"), ("time", "time_warn")):
            latest = next((p for p in reversed(s["points"]) if p.get(key)), None)
            if latest is None:
                continue
            reason = _report_warning(profile_of(latest[key]), key)
            if reason:
                latest[warn_key] = reason


def main_series(rows: list[dict]) -> list[dict]:
    """Daily main runs, one series per (model, scenario), one point per day (group of runs)."""
    daily = [r for r in rows if (r.get("label") or "").startswith("daily-") and r.get("source") == "main"]
    by_series: dict[str, list[dict]] = defaultdict(list)
    for r in daily:
        # TP rows published before series_key told them apart carry their one-GPU twin's key
        by_series[series_key(r) if r.get("tp") else r["series_key"]].append(r)
    series = []
    for key, srows in by_series.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in srows:
            groups[r["group_id"]].append(r)
        points = []
        for gid, g in sorted(groups.items(), key=lambda kv: min(r["started_at"] for r in kv[1])):
            ok = [r for r in g if r["success"]]
            point = {
                "date": min(r["started_at"] for r in g),
                "group": gid,
                "commit": g[0]["commit_id"],
                "subject": g[0].get("commit_subject") or "",
                "runs": len(g),
                "failed": len(g) - len(ok),
                "values": {},
            }
            for m, (prefix, *_rest) in METRICS.items():
                vals = [v for v in (value(r, prefix) for r in ok) if v is not None]
                if vals:
                    point["values"][m] = [statistics.median(vals), min(vals), max(vals)]
            points.append(point)
        first = srows[0]
        series.append(
            {
                "key": key,
                # the daily serve suite: a multi-turn chat on `transformers serve` (tperf.serve.bench)
                "group": "Serve" if (first.get("scenario") or "").startswith("serve:") else "Generation",
                "suite": first["label"].removeprefix("daily-"),
                "model": first["model_id"],
                "scenario": scenario_label(first),
                "gpu": on_box(f"{first.get('gpu_name')} #{first.get('gpu_index')}", first),
                "instance_type": first.get("instance_type"),  # which bench box ran it (the dashboard's box list)
                "points": points,
                "bisect": bisect_job(srows[-1]),
            }
        )
    return every_day(sorted(series, key=lambda s: (s["model"], s["scenario"])))


def bisect_job(row: dict) -> dict | None:
    """What `tperf bisect worker` needs to rerun this series' one scenario: its harness config and the bench arguments
    without the suite's own scenario selection (--config-file, --level) or launch (--enable-tp, --nproc-per-node: the
    worker launches it under torchrun from "tp", the GPU count, as `tperf ab` does with TP). A serve scenario is
    {"serve": <name in serve-multiturn.jsonl>}. None for what the bisect cannot rerun."""
    scenario = row.get("scenario") or ""
    if scenario.startswith("serve:"):
        return {"serve": scenario.removeprefix("serve:"), "bench": "serve"}
    if not row.get("bench_args"):
        return None
    args, skip = [], False
    for token in row["bench_args"].split():
        if skip:
            skip = False
        elif token in ("--config-file", "--level", "--nproc-per-node"):
            skip = True
        elif token != "--enable-tp":
            args.append(token)
    config: dict = {"attn_implementation": row.get("attn_implementation")}
    if row.get("compile_mode") is not None:
        config["compile_kwargs"] = {"mode": row["compile_mode"]}
    if row.get("continuous_batching"):
        config["continuous_batching"] = True
    if row.get("kernelize"):
        config["kernelize"] = True
    if (row.get("pp_size") or 1) > 1:
        config["pp_size"] = row["pp_size"]
    job = {"bench_args": " ".join(args), "config": config}
    world = world_size(row["bench_args"])
    if row.get("tp") or world > 1 or (row.get("pp_size") or 1) > 1:
        # TP rows published before the daily run recorded --nproc-per-node all came from its two-GPU suite
        job.update(bench="parallel", tp=world if world > 1 else 2)
    return job


PROCESSOR_KEYS = ("model", "inputs", "batch", "backend", "component", "stage", "threads")


def processor_job(row: dict) -> dict:
    """What a PR bench needs to rerun one tperf.processors.bench scenario: its scenarios.jsonl line."""
    line = {k: row[k] for k in PROCESSOR_KEYS if row.get(k) is not None}
    return {"bench": "processors", "processors": line, "name": row["name"]}


def box_key(name: str, row: dict) -> str:
    """A CPU suite's series key: its scenario name, and the box when the row names one (two boxes run the daily)."""
    return f"{name} @ {row['instance_type']}" if row.get("instance_type") else name


def on_box(where: str, row: dict) -> str:
    """A card's hardware line, ending with the box (instance type) that ran it."""
    return f"{where} · {row['instance_type']}" if row.get("instance_type") else where


def hosts(rows: list[dict]) -> str:
    """The page header's hardware: every box that ran the latest day's daily, one "instance · GPU · clock" each."""
    if not rows:
        return ""
    day = max(r.get("started_at") or "" for r in rows)[:10]
    seen = dict.fromkeys(
        f"{r.get('instance_type', '')} · {r.get('gpu_name', '')} · SM clock {r.get('sm_clock_mhz', '')} MHz"
        for r in rows
        if (r.get("started_at") or "")[:10] == day
    )
    return " / ".join(seen)


def every_day(series: list[dict]) -> list[dict]:
    """Only what runs every day. A series is kept if it has a point in the latest daily run (a series whose settings
    changed gets a new key and stops getting points), with the metrics that have a value in each of its points of the
    last DAILY_WINDOW daily runs: a scenario that fails some days, or a metric a harness patch did not always record,
    is left out until it has run cleanly for DAILY_WINDOW days in a row."""
    days = sorted({p["date"][:10] for s in series for p in s["points"]})
    if not days:
        return series
    first = days[-DAILY_WINDOW:][0]
    kept = []
    for s in series:
        if s["points"][-1]["date"][:10] != days[-1]:
            continue
        recent = [p for p in s["points"] if p["date"][:10] >= first]
        metrics = set.intersection(*(set(p["values"]) for p in recent))
        if not metrics:
            continue
        for p in s["points"]:
            p["values"] = {k: v for k, v in p["values"].items() if k in metrics}
        kept.append({**s, "metrics": sorted(metrics)})
    return kept


def processor_series(rows: list[dict]) -> list[dict]:
    """Daily tperf.processors.bench runs, one series per scenario, one point per day: the median of the runs' medians and
    their min-max, the GPU -> CPU syncs per call (encoder stages) and the output hashes."""
    daily = [r for r in rows if (r.get("label") or "").startswith("daily-") and r.get("source") == "main"]
    by_name: dict[str, list[dict]] = defaultdict(list)
    for r in daily:
        by_name[box_key(r["name"], r)].append(r)
    series = []
    for name, srows in by_name.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in srows:
            groups[r["group_id"]].append(r)
        points = []
        for gid, g in sorted(groups.items(), key=lambda kv: min(r["started_at"] or "" for r in kv[1])):
            ok = [r for r in g if r["success"] and num(r.get("median_ms"))]
            point = {
                "date": min(r["started_at"] or "" for r in g),
                "commit": g[0]["commit_id"] or "",
                "subject": g[0].get("commit_subject") or "",
                "group": gid,  # the day's processors profile, if any (tperf.processors.profile)
                "runs": len(g),
                "failed": len(g) - len(ok),
                "values": {},
            }
            if ok:
                medians = [r["median_ms"] for r in ok]
                point["values"]["time"] = [statistics.median(medians), min(medians), max(medians)]
                syncs = [r["syncs"] for r in ok if r.get("syncs") is not None]
                if syncs:
                    point["values"]["syncs"] = [statistics.median(syncs), min(syncs), max(syncs)]
                    point["sync_sources"] = json.loads(ok[-1].get("sync_sources") or "{}")
                point["outputs"] = sorted({r["output_sha256"] for r in ok if r.get("output_sha256")})
            points.append(point)
        r0 = srows[0]
        stage = r0.get("stage") or "processor"
        parts = [r0["inputs"], f"b{r0['batch']}"]
        if r0.get("component") not in (None, "processor"):
            parts.append(r0["component"])
        if r0.get("backend"):
            parts.append(r0["backend"])
        if stage == "encoder":
            parts.append("encoder")
        elif stage == "both":
            parts.append("processor + encoder")
        where = f"{r0.get('threads')} CPU threads" + (f" · {r0.get('gpu_name')}" if stage != "processor" else "")
        series.append(
            {
                "key": name,
                "group": "Multimodal processors (CPU)" if stage == "processor" else "Multimodal encoders (GPU, bf16)",
                "metric": "time",
                "suite": "processors",
                "bisect": processor_job(srows[-1]),
                "model": r0["model"],
                "scenario": " · ".join(parts),
                "gpu": on_box(where, r0),
                "points": points,
            }
        )
    order = {"Multimodal processors (CPU)": 0}
    return every_day(sorted(series, key=lambda s: (order.get(s["group"], 1), s["model"], s["scenario"])))


def rustlib_series(rows: list[dict]) -> list[dict]:
    """Daily `tperf rustlib run` results, one series per scenario, one point per day: the median of the runs' medians and
    their min-max for the library's throughput (tokens/s for tokenize, MB/s for safetensors)."""
    daily = [r for r in rows if (r.get("label") or "").startswith("daily-") and r.get("source") == "main"]
    by_name: dict[str, list[dict]] = defaultdict(list)
    for r in daily:
        by_name[box_key(r["name"], r)].append(r)
    series = []
    for name, srows in by_name.items():
        r0 = srows[0]
        is_tok = r0.get("bench") == "tokenize"
        metric, field = ("tok_s", "tokens_per_s") if is_tok else ("mb_s", "mb_per_s")
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in srows:
            groups[r["group_id"]].append(r)
        points = []
        for gid, g in sorted(groups.items(), key=lambda kv: min(r["started_at"] or "" for r in kv[1])):
            ok = [r for r in g if r["success"] and num(r.get(field))]
            point = {
                "date": min(r["started_at"] or "" for r in g),
                "commit": g[0]["commit_id"] or "",
                "subject": g[0].get("commit_subject") or "",
                "runs": len(g),
                "failed": len(g) - len(ok),
                "values": {},
            }
            if ok:
                vals = [r[field] for r in ok]
                point["values"][metric] = [statistics.median(vals), min(vals), max(vals)]
            points.append(point)
        if is_tok:
            scenario = f"{(r0.get('tokenizer') or '').split('/')[-1]} · b{r0.get('batch_size')} · s{r0.get('seq_len')} · {r0.get('mode')}"
            where = f"{r0.get('cpu_model') or 'CPU'} · tokenizers {r0.get('tokenizers_version') or ''}"
        else:
            scenario = f"{r0.get('size_mb')} MB · {r0.get('loader')} · {r0.get('cache') or 'warm'}"
            where = f"{r0.get('cpu_model') or 'CPU'} · safetensors {r0.get('safetensors_version') or ''}"
        series.append({
            "key": name,
            "group": "Rust libraries (tokenizers, safetensors)",
            "metric": metric,
            "suite": "rustlib",
            "model": "tokenizers" if is_tok else "safetensors",
            "scenario": scenario,
            "gpu": on_box(where, r0),
            "points": points,
        })  # fmt: skip
    return every_day(sorted(series, key=lambda s: (s["model"], s["scenario"])))


def ab_results(rows: list[dict]) -> list[dict]:
    by_ab: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("ab_id"):
            by_ab[r["ab_id"]].append(r)
    out = []
    for ab_id, arows in by_ab.items():
        result = analyze(arows)
        base = next((r for r in arows if r["ab_side"] == "base"), {})
        head = next((r for r in arows if r["ab_side"] == "head"), {})
        out.append(
            {
                "ab_id": ab_id,
                "date": min(r["started_at"] for r in arows),
                "pr": base.get("pr_number") or head.get("pr_number"),
                "model": arows[0]["model_id"],
                "base_commit": base.get("commit_id"),
                "head_commit": head.get("commit_id"),
                "bench_args": re.sub(
                    r"--config-file \S*/",
                    "--config-file ",
                    arows[0].get("bench_args") or "",
                ),
                "scenarios": [
                    {
                        "scenario": tp_prefix(arows[0])
                        + (scenario_label(e["pairs"][0][1]["base"]) if e["pairs"] else e["scenario"]),
                        "rounds": e["rounds"],
                        "metrics": [
                            {
                                k: m[k]
                                for k in (
                                    "name",
                                    "base",
                                    "head",
                                    "change_pct",
                                    "ci",
                                    "verdict",
                                )
                            }
                            for m in e["metrics"]
                        ],
                        "counters": e["counters"],
                    }
                    for e in result["scenarios"]
                ],
                "failed": [scenario_label_from_name(s) for s in result["failed"]],
            }
        )
    return sorted(out, key=lambda a: a["date"], reverse=True)


def tp_prefix(row: dict) -> str:
    """ "TP2 · " for a tensor-parallel A/B: tperf ab records the torchrun size in bench_args (scenario names say no_tp)."""
    m = re.search(r"--nproc-per-node (\d+)", row.get("bench_args") or "")
    return f"TP{m.group(1)} · " if m else ""


def scenario_label_from_name(name: str) -> str:
    """Readable label from a harness scenario name (failed scenarios have no row fields to build one from)."""
    m = re.match(r"^w\d+_i\d+-(?:un)?monitored-b(\d+)_s(\d+)_n(\d+)-(\w+?)-(.*)$", name)
    if not m:
        return name
    b, s, n, attn, rest = m.groups()
    parts = [attn]
    if "-compiled" in "-" + rest:
        parts.append("compiled")
    if "_guard_filter-" in rest:
        parts.append("guard filter")
    if "-kernelized" in "-" + rest:
        parts.append("kernels")
    if rest.endswith("-cb-no_tp") or "-cb-" in rest:
        parts.append("continuous batching")
    return " + ".join(parts) + f" · b{b} · {s}+{n} tokens"


def pr_titles(numbers) -> dict:
    """PR titles from the public GitHub API (best effort: the pages work without them)."""
    import urllib.request

    titles = {}
    for n in numbers:
        try:
            req = urllib.request.Request(
                f"https://api.github.com/repos/huggingface/transformers/pulls/{n}",
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "transformers-perf-dashboard",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                titles[n] = json.load(r).get("title") or ""
        except Exception as e:  # rate limit, network
            print(f"warning: no title for PR #{n}: {e}", file=sys.stderr)
    return titles


VERDICT_CLASS = {
    "REGRESSION": "regression",
    "improvement": "improvement",
    "no change": "same",
    "inconclusive": "inconclusive",
}


def link_ab_profiles(abs_: list[dict], reports: dict[str, str], days: int = MEMORY_DAYS) -> list[str]:
    """Set run["profiles"] ({side: the report's path in the Space}) on the A/B runs of the last `days` days whose base
    and head were profiled (tperf ab with PROFILE: groups <ab id>-base and <ab id>-head); returns their groups."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    groups = []
    for run in abs_:
        if run["date"] < cutoff:
            continue
        for side in ("base", "head"):
            group = f"{run['ab_id']}-{side}"
            if group in reports:
                run.setdefault("profiles", {})[side] = f"memory/{group}/report.html"
                groups.append(group)
    return groups


def build(
    rows: list[dict],
    proc_rows: list[dict] = (),
    reports: dict[str, str] | None = None,
    rust_rows: list[dict] = (),
    dataset: str = DATASET,
) -> dict[str, dict]:
    """Page file name -> page data. With `reports` (memory_reports), pages["_memory"] lists the reports to copy."""
    common = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "host": hosts(rows),
        "metrics": {k: {"label": v[1], "unit": v[2], "higher_is_better": v[3]} for k, v in METRICS.items()},
    }
    series = main_series(rows)
    procs = processor_series(list(proc_rows))
    memory = link_memory_reports([*series, *procs], reports or {})
    if reports:
        link_time_reports(series, time_reports(dataset))
    rusts = rustlib_series(list(rust_rows))
    abs_ = ab_results(rows)
    memory += link_ab_profiles(abs_, reports or {})
    if reports:
        annotate_report_warnings(series, dataset)
    by_pr: dict[int | None, list[dict]] = defaultdict(list)
    for a in abs_:
        by_pr[int(a["pr"]) if a["pr"] else None].append(a)
    titles = pr_titles(sorted(n for n in by_pr if n is not None))

    pages = {}
    prs = []
    for n, runs in sorted(by_pr.items(), key=lambda kv: max(a["date"] for a in kv[1]), reverse=True):
        file = f"pr-{n}.html" if n else "benchmark-changes.html"
        label = f"PR #{n}" if n else "Benchmark changes"
        counts: dict[str, int] = defaultdict(int)
        for sc in runs[0]["scenarios"]:  # latest run
            for m in sc["metrics"]:
                counts[next(c for k, c in VERDICT_CLASS.items() if m["verdict"].startswith(k))] += 1
        prs.append(
            {
                "file": file,
                "label": label,
                "title": titles.get(n, "") if n else "Benchmark harness changes, main vs main",
                "runs": len(runs),
                "last_date": runs[0]["date"],
                "models": sorted({a["model"] for a in runs}),
                "verdicts": counts,
            }
        )
        heading = f"PR #{n}" + (f": {titles[n]}" if titles.get(n) else "") if n else "Benchmark changes (main vs main)"
        pages[file] = {
            **common,
            "page": {
                "kind": "ab",
                "file": file,
                "nav": label,
                "heading": heading,
                "link": f"https://github.com/huggingface/transformers/pull/{n}" if n else None,
            },
            "abs": runs,
        }
    points = [p for s in series + procs + rusts for p in s["points"]]
    last = max(points, key=lambda p: p["date"]) if points else None
    shown = {m for s in series for m in s["metrics"]}
    pages["main.html"] = {
        **common,
        "metrics": {k: v for k, v in common["metrics"].items() if k in shown},
        "series_metrics": {
            k: {"label": v[0], "unit": v[1], "higher_is_better": v[2]}
            for k, v in {**PROCESSOR_METRICS, **RUSTLIB_METRICS}.items()
        },
        "page": {
            "kind": "main",
            "file": "main.html",
            "nav": "main",
            "heading": "transformers main, daily",
        },
        "series": series + procs + rusts,
    }
    pages["index.html"] = {
        **common,
        "page": {"kind": "index", "file": "index.html", "heading": "transformers perf"},
        "main": {
            "series": len(series) + len(procs) + len(rusts),
            "days": len({p["date"][:10] for p in points}),
            "last_date": last["date"] if last else None,
            "last_commit": last["commit"] if last else "",
        },
        "prs": prs,
    }
    for page in pages.values():  # ?page=<file> links resolve to these
        page["files"] = sorted(pages)
    pages["_memory"] = {group: (reports or {})[group] for group in memory}
    return pages


def copy_memory_reports(dataset: str, memory: dict[str, str], out: Path) -> None:
    """The linked memory reports (and their flamegraphs) into out/memory/<group>/; self-contained pages."""
    from huggingface_hub import hf_hub_download

    for group, directory in memory.items():
        dest = out / "memory" / group
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("report.html", "host-flamegraph.html", "time.html", "kernel-timeline.html"):
            try:
                local = hf_hub_download(dataset, f"{directory}/{name}", repo_type="dataset")
            except Exception as e:  # a report without a flamegraph (--no-memray) is still a report
                print(f"memory report {group}/{name}: {e!r}", file=sys.stderr)
                continue
            (dest / name).write_bytes(Path(local).read_bytes())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=DATASET)
    p.add_argument(
        "--out",
        required=True,
        help="directory to write index.html (and the Space README) to",
    )
    p.add_argument(
        "--publish",
        help="static Space to upload to, e.g. hf-internal-testing/transformers-perf-dashboard",
    )
    a = p.parse_args(argv)

    pages = build(
        load_rows(a.dataset),
        load_rows(a.dataset, "processors"),
        memory_reports(a.dataset),
        load_rows(a.dataset, "rustlib"),
        dataset=a.dataset,
    )
    memory = pages.pop("_memory")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.html"), *out.glob("memory/*/*.html")]:
        old.unlink()
    copy_memory_reports(a.dataset, memory, out)
    template = (HERE / "template.html").read_text(encoding="utf-8")
    for file, data in pages.items():
        payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
        title = "transformers perf" if file == "index.html" else f"{data['page']['nav']} · transformers perf"
        html = template.replace("__TITLE__", title.replace("<", "&lt;")).replace("__DATA__", payload)
        (out / file).write_text(html, encoding="utf-8")
    (out / "README.md").write_text(
        "---\ntitle: transformers perf\nemoji: 📈\ncolorFrom: blue\ncolorTo: gray\nsdk: static\npinned: false\n---\n\n"
        f"Generated from the private dataset `{a.dataset}` by `tperf.dashboard.build` "
        "(huggingface/transformers-perf). Do not edit by hand.\n",
        encoding="utf-8",
    )
    print(f"{len(pages)} pages, {len(memory)} memory reports -> {out}")
    if a.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(
            a.publish,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        info = api.upload_folder(
            folder_path=str(out),
            repo_id=a.publish,
            repo_type="space",
            allow_patterns=["*.html", "README.md"],  # memory/<group>/*.html included
            delete_patterns=["*.html"],  # pages of A/B runs that no longer exist, memory reports past MEMORY_DAYS
            commit_message=f"Update dashboard ({pages['index.html']['generated_at']})",
        )
        print(f"published: https://huggingface.co/spaces/{a.publish} ({info.oid[:10]})")


if __name__ == "__main__":
    main()
