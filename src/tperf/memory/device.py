"""The device pass of `tperf memory profile`: does the GPU wait for Python?

A decode step is fast only if the host queues the next step's kernels while the GPU still runs the current ones. Every
operation that makes the host wait for the device (`.item()`, `bool()`, `.cpu()` or `.tolist()` of a CUDA tensor,
`nonzero`, `torch.cuda.synchronize`) drains that queue: the GPU finishes, then idles while the host runs whatever
Python comes next. A CPU sampler (the python pass) cannot see this. It charges the wait to the line that blocked, which
reads as a hot spot but is the GPU working; the cost is the host work after it, when the GPU has nothing queued.

Three generations after the warm-up one, each measuring one thing:
- syncs: `torch.cuda.set_sync_debug_mode("warn")` makes PyTorch warn on every synchronizing operation; each warning is
  counted with the Python stack that made it, grouped by the first frame outside torch (the call site);
- idle: `torch.profiler` with CUDA activity only (CUPTI's buffers, next to no host cost): the share of the generation
  the GPU spent with nothing running, from its first kernel to its last;
- attribution: `torch.profiler` with host activity and Python stacks: which host functions ran while the GPU idled.
  The Python tracer slows the host down, so this run's gaps are longer than real ones: only their shares are used.
  The same trace has the host's calls into the CUDA runtime: the time blocked in synchronizations and copies back to
  the host, per call site. Each profiled generation is a record_function span (REGION), so the trace shows it and
  the gaps are taken inside it.

`summarize_syncs`, `gpu_idle` and `gap_attribution` need only the standard library (the report and the tests use them
without torch); `record_device` runs the three generations and needs torch.
"""

import gzip
import json
import re
import traceback
import warnings
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


SYNC_MESSAGE = "synchronizing CUDA operation"  # PyTorch's warning in sync debug mode
GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")  # chrome trace "cat" of device activity
TOP = 15
STACK_DEPTH = 6  # frames kept per sync site, from the call site outwards

# Kernel-name categories for the prefill/decode breakdown (gemm = weight matmuls, attention = SDPA/flash)
KERNEL_CATEGORIES = [
    ("nccl", re.compile(r"nccl", re.I)),
    ("attention", re.compile(r"flash|fmha|attention|sdpa|efficient|softmax", re.I)),
    ("gemm", re.compile(r"gemm|gemv|cutlass|xmma|cublas|sm80_|sm86_|ampere_|matmul|splitk|dot", re.I)),
    ("triton", re.compile(r"^triton_")),
]


def kernel_category(name: str) -> str:
    for cat, pattern in KERNEL_CATEGORIES:
        if pattern.search(name):
            return cat
    return "other"


def categorize_kernels(events: list[dict]) -> dict:
    """Kernel time by category and the largest kernels, from a chrome trace (stdlib only)."""
    by_cat_ms: dict[str, float] = defaultdict(float)
    by_cat_n: Counter = Counter()
    by_name: dict[str, float] = defaultdict(float)
    for k in (e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"):
        cat = kernel_category(k["name"])
        dur = k.get("dur", 0) / 1000
        by_cat_ms[cat] += dur
        by_cat_n[cat] += 1
        by_name[k["name"]] += dur
    busy_us = sum(e - s for s, e in gpu_intervals(events))
    return {"gpu_busy_ms": busy_us / 1000, "kernels_ms": dict(by_cat_ms), "kernels_n": dict(by_cat_n),
            "by_name": dict(by_name)}  # fmt: skip


def short_path(filename: str) -> str:
    """transformers/..., torch/..., tperf/... or the file name: like tperf.memory.report.short_path. The profiler
    already names files relative to their package (transformers/generation/utils.py)."""
    filename = filename if filename.startswith("/") else f"/{filename}"
    for anchor in ("/transformers/", "/tperf/", "/torch/", "/site-packages/"):
        if anchor in filename:
            head = anchor.strip("/") if anchor != "/site-packages/" else ""
            rest = filename.rsplit(anchor, 1)[1]
            return f"{head}/{rest}" if head else rest
    return filename.rsplit("/", 1)[-1]


def _internal(filename: str) -> bool:
    """Frames that are not a call site: PyTorch itself, the warnings machinery, this module."""
    # Python 3.14 moved the warnings machinery to _py_warnings.py
    return "/torch/" in filename or filename.endswith(("/warnings.py", "/_py_warnings.py", "/tperf/memory/device.py"))


def area_of(label: str) -> str:
    if label.startswith("tperf/"):
        return "benchmark tool"
    if label.startswith("transformers/models/"):
        return "transformers models"
    if label.startswith("transformers/generation/"):
        return "transformers generation"
    if label.startswith("transformers/"):
        return "transformers, other"
    return "other"


# --------------------------------------------------------------------------------------------------------------- syncs


def sync_site(stack: list[tuple[str, int, str]]) -> tuple[str, list[str]]:
    """(call site, its stack) of one synchronizing call; stack is outermost first, as traceback.extract_stack gives."""
    labels = [f"{short_path(f)}:{line} {name}" for f, line, name in stack if not _internal(f)]
    if not labels:
        return "torch (no caller outside torch)", []
    return labels[-1], labels[::-1][:STACK_DEPTH]


def summarize_syncs(calls: list[list[tuple[str, int, str]]], tokens: int, generations: int) -> dict:
    """Synchronizing calls grouped by call site; per token excludes the benchmark tool's own (one per generation)."""
    sites: dict[str, dict] = {}
    for stack in calls:
        site, frames = sync_site(stack)
        s = sites.setdefault(site, {"site": site, "area": area_of(site), "count": 0, "stack": frames})
        s["count"] += 1
    rows = sorted(sites.values(), key=lambda s: -s["count"])
    workload = sum(s["count"] for s in rows if s["area"] != "benchmark tool")
    return {
        "total": sum(s["count"] for s in rows),
        "workload": workload,
        "tokens": tokens,
        "generations": generations,
        "per_token": workload / tokens if tokens else None,
        "sites": rows[:TOP],
    }


class SyncRecorder:
    """Every synchronizing CUDA operation while active, with its Python stack (outermost first)."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, int, str]]] = []

    def _show(self, message, category, filename, lineno, file=None, line=None) -> None:
        if SYNC_MESSAGE in str(message):
            # The warning is raised while the synchronizing call returns to Python: the stack is its caller's
            self.calls.append([(f.filename, f.lineno or 0, f.name) for f in traceback.extract_stack()[:-1]])
        else:
            self._previous(message, category, filename, lineno, file, line)

    def __enter__(self) -> "SyncRecorder":
        import torch

        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.filterwarnings("always", message=f".*{SYNC_MESSAGE}.*")
        self._previous = warnings.showwarning
        warnings.showwarning = self._show
        torch.cuda.set_sync_debug_mode("warn")
        return self

    def __exit__(self, *exc) -> None:
        import torch

        torch.cuda.set_sync_debug_mode("default")
        self._catch.__exit__(*exc)


# ---------------------------------------------------------------------------------------------------------------- idle


def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            if end > out[-1][1]:
                out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def gpu_intervals(events: list[dict]) -> list[tuple[float, float]]:
    """Merged [start, end) of device activity, in µs, from chrome-trace events."""
    return merge([(e["ts"], e["ts"] + e.get("dur", 0)) for e in events
                  if e.get("ph") == "X" and e.get("cat") in GPU_CATEGORIES])  # fmt: skip


def gaps_of(busy: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(a[1], b[0]) for a, b in zip(busy, busy[1:]) if b[0] > a[1]]


def gpu_idle(events: list[dict], tokens: int) -> dict | None:
    """How much of the window between the first and the last device activity the GPU spent idle."""
    busy = gpu_intervals(events)
    if not busy:
        return None
    window = busy[-1][1] - busy[0][0]
    busy_us = sum(e - s for s, e in busy)
    gaps = [e - s for s, e in gaps_of(busy)]
    idle_us = window - busy_us
    ordered = sorted(gaps)
    copies = _copy_us(events)
    return {
        "window_ms": window / 1e3,
        "busy_ms": busy_us / 1e3,
        "idle_ms": idle_us / 1e3,
        "idle_share": idle_us / window if window else 0.0,
        "tokens": tokens,
        "busy_ms_per_token": busy_us / 1e3 / tokens if tokens else None,
        "idle_ms_per_token": idle_us / 1e3 / tokens if tokens else None,
        "gaps": len(gaps),
        "gap_mean_us": idle_us / len(gaps) if gaps else 0.0,
        "gap_p95_us": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if gaps else 0.0,
        "gap_max_us": ordered[-1] if gaps else 0.0,
        # copies between host and device, as a share of the window (the device-side events name the direction)
        "h2d_share": copies["HtoD"] / window if window else 0.0,
        "d2h_share": copies["DtoH"] / window if window else 0.0,
        # idle time in gaps of each size: many short ones are launch overhead, one long one per step is a stall
        "idle_by_gap_ms": {
            label: sum(g for g in gaps if lo <= g < hi) / 1e3
            for label, lo, hi in (
                ("< 10 µs", 0, 10),
                ("10-100 µs", 10, 100),
                ("0.1-1 ms", 100, 1000),
                ("≥ 1 ms", 1000, float("inf")),
            )  # fmt: skip
        },
    }


def _copy_us(events: list[dict]) -> dict[str, float]:
    """µs of device copies per direction: kineto names them 'Memcpy HtoD (Pageable -> Device)' and the like."""
    out = {"HtoD": 0.0, "DtoH": 0.0}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") == "gpu_memcpy":
            for direction in out:
                if direction in e.get("name", ""):
                    out[direction] += e.get("dur", 0)
    return out


LAUNCHES = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch")
EMPTY_QUEUE_US = 10.0  # a kernel starting this soon after its launch call found nothing ahead of it on the GPU


def _correlation(e: dict):
    return (e.get("args") or {}).get("correlation")


def launch_delays(events: list[dict], window: tuple[float, float] | None = None) -> dict | None:
    """Delay between each host launch and the start of its first kernel, matched by correlation id. A long delay is
    a deep queue (the host is ahead, good); a kernel that starts right after its launch found the GPU's queue empty,
    so the GPU was waiting for the host. Taken from the traced run: the tracer slows the host, which empties the queue
    more often than without it, so the empty share is an upper bound."""
    first_start: dict = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in GPU_CATEGORIES and (c := _correlation(e)) is not None:
            first_start[c] = min(first_start.get(c, e["ts"]), e["ts"])
    delays = []
    for e in events:
        if e.get("ph") != "X" or e.get("cat") != "cuda_runtime" or e.get("name") not in LAUNCHES:
            continue
        if window is not None and not window[0] <= e["ts"] <= window[1]:
            continue
        if (start := first_start.get(_correlation(e))) is not None:
            delays.append(max(0.0, start - e["ts"]))
    if not delays:
        return None
    delays.sort()
    return {
        "launches": len(delays),
        "median_us": delays[len(delays) // 2],
        "p95_us": delays[min(len(delays) - 1, int(0.95 * len(delays)))],
        "empty_queue_share": sum(d < EMPTY_QUEUE_US for d in delays) / len(delays),
    }


# --------------------------------------------------------------------------------------------------------- attribution


def python_label(name: str) -> str:
    """'…/transformers/generation/utils.py(395): __call__' -> 'transformers/generation/utils.py:395 __call__'."""
    if "(" in name and "): " in name:
        path, rest = name.split("(", 1)
        line, func = rest.split("): ", 1)
        return f"{short_path(path)}:{line} {func}"
    return re.sub(r" at 0x[0-9a-f]+", "", name)  # built-ins carry their object's address


def self_intervals(events: list[dict]) -> list[tuple[str, float, float]]:
    """(name, start, end) pieces of each event's own time, children removed: events of one thread, nested."""
    out: list[tuple[str, float, float]] = []
    stack: list[list] = []  # [name, end, cursor]

    def close_until(t: float) -> None:
        while stack and stack[-1][1] <= t:
            name, end, cursor = stack.pop()
            if end > cursor:
                out.append((name, cursor, end))
            if stack:
                stack[-1][2] = end

    for e in sorted(events, key=lambda e: (e["ts"], -e.get("dur", 0))):
        start, end = e["ts"], e["ts"] + e.get("dur", 0)
        close_until(start)
        if stack:
            parent = stack[-1]
            if start > parent[2]:
                out.append((parent[0], parent[2], start))
            parent[2] = max(parent[2], min(end, parent[1]))
            end = min(end, parent[1])
        stack.append([e["name"], end, start])
    close_until(float("inf"))
    return out


def overlap(pieces: list[tuple[str, float, float]], gaps: list[tuple[float, float]]) -> dict[str, float]:
    """µs of each name's pieces that fall inside a gap (both lists sorted by start)."""
    totals: dict[str, float] = defaultdict(float)
    pieces = sorted(pieces, key=lambda p: p[1])
    j = 0
    for name, s, e in pieces:
        while j < len(gaps) and gaps[j][1] <= s:
            j += 1
        k = j
        while k < len(gaps) and gaps[k][0] < e:
            o = min(e, gaps[k][1]) - max(s, gaps[k][0])
            if o > 0:
                totals[name] += o
            k += 1
    return totals


REGION = "tperf generation"  # record_function around each profiled generation: the window of the analysis
# Host calls into the CUDA runtime that wait for the device: the synchronizations, and copies that return only once
# done (a device-to-host copy into pageable memory; the trace does not say the direction, so a copy that took long is
# taken as one that waited)
BLOCKING = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy")
BLOCKING_COPY_US = 20.0


def region(events: list[dict]) -> tuple[float, float] | None:
    """[start, end] of the profiled generation(s), from their record_function spans (None without host activity)."""
    spans = [(e["ts"], e["ts"] + e.get("dur", 0)) for e in events if e.get("ph") == "X" and e.get("name") == REGION]
    return (min(s for s, _ in spans), max(e for _, e in spans)) if spans else None


def _call_site(label: str) -> bool:
    return not label.startswith("<") and not label.startswith("torch/") and ".py:" in label


def blocking_sites(events: list[dict], python: list[dict]) -> dict:
    """Host time blocked in the CUDA runtime, charged to the innermost Python frame outside torch that called it."""
    # a copy's direction is on its device-side event, reached by correlation id; without it, a slow copy is taken as
    # one that waited
    to_host = {_correlation(e) for e in events if e.get("cat") == "gpu_memcpy" and "DtoH" in e.get("name", "")}

    def waits(e: dict) -> bool:
        if e["name"] in BLOCKING[:3]:
            return True
        if not e["name"].startswith("cudaMemcpy"):
            return False
        c = _correlation(e)
        return c in to_host if c is not None and to_host else e.get("dur", 0) >= BLOCKING_COPY_US

    blocked = [e for e in events if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and waits(e)]
    python = sorted(python, key=lambda e: e["ts"])
    starts = [e["ts"] for e in python]
    sites: dict[str, dict] = {}
    for b in blocked:
        end = b["ts"] + b.get("dur", 0)
        site = "outside Python"
        i = bisect_right(starts, b["ts"]) - 1
        # enclosing frames start before the call and end after it; the first call site walking back is the innermost
        while i >= 0:
            p = python[i]
            if p["ts"] + p.get("dur", 0) >= end and _call_site(label := python_label(p["name"])):
                site = label
                break
            i -= 1
        s = sites.setdefault(site, {"site": site, "area": area_of(site), "count": 0, "ms": 0.0})
        s["count"] += 1
        s["ms"] += b.get("dur", 0) / 1e3
    rows = sorted(sites.values(), key=lambda s: -s["ms"])
    return {"blocked_ms": sum(s["ms"] for s in rows), "sites": rows[:TOP]}


def gap_attribution(events: list[dict], min_gap_us: float = 10.0) -> dict | None:
    """Which host Python functions ran while the GPU idled (gaps of at least min_gap_us), by their own time, inside
    the profiled generation (REGION) when the trace has it; and where the host blocked on the device."""
    window = region(events)
    gaps = [
        (s, e) for s, e in gaps_of(gpu_intervals(events))
        if e - s >= min_gap_us and (window is None or (s >= window[0] and e <= window[1]))
    ]  # fmt: skip
    python = [e for e in events if e.get("ph") == "X" and e.get("cat") == "python_function"]
    if not gaps or not python:
        return None
    by_thread: dict = defaultdict(list)
    for e in python:
        by_thread[e.get("tid")].append(e)
    # the thread that launched the work: the one with the most Python time inside the window
    tid = max(by_thread, key=lambda t: sum(e.get("dur", 0) for e in by_thread[t]))
    totals = overlap(self_intervals(by_thread[tid]), gaps)
    gap_us = sum(e - s for s, e in gaps)
    rows = sorted(totals.items(), key=lambda kv: -kv[1])
    return {
        "launch": launch_delays(events, window),
        "blocking": blocking_sites(
            [e for e in events if e.get("tid") == tid or e.get("cat") != "cuda_runtime"], by_thread[tid]
        ),
        "gap_ms": gap_us / 1e3,
        "covered_ms": sum(totals.values()) / 1e3,  # less than gap_ms: host time outside Python (C++, the driver)
        "functions": [
            {"function": python_label(n), "area": area_of(python_label(n)), "ms": us / 1e3, "share": us / gap_us}
            for n, us in rows[:TOP]
        ],  # fmt: skip
    }


# -------------------------------------------------------------------------------------------------------------- record


def read_capture(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def read_trace(path: Path) -> list[dict]:
    return read_capture(path).get("traceEvents", [])


def _gzip(src: Path, dst: Path) -> None:
    with open(src, "rb") as f, gzip.open(dst, "wb", compresslevel=6) as g:
        while chunk := f.read(1 << 20):
            g.write(chunk)
    src.unlink()


def record_device(generate, tokens: int, out: Path, gen_tokens: int | None = None, graph_capture=None) -> dict:
    """The device generations (generate() runs one, warmed up), their traces written to out -> the device summary.
    generate(n) runs n new tokens; gen_tokens is the scenario's token count, for the prefill/decode kernel split."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    with SyncRecorder() as recorder:
        generate()
    syncs = summarize_syncs(recorder.calls, tokens, 1)

    raw = out / "device_trace.json"
    with profile(activities=[ProfilerActivity.CUDA]) as prof, torch.profiler.record_function(REGION):
        generate()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(raw))
    full_events = read_trace(raw)
    idle = gpu_idle(full_events, tokens)
    _gzip(raw, out / "device_trace.json.gz")

    # Prefill vs decode, by kernel category: one prefill-only generation against the full one above, per decode step.
    kernels = None
    steps = (gen_tokens - 1) if gen_tokens else 0
    if steps > 0:
        raw_p = out / "device_trace_prefill.json"
        with profile(activities=[ProfilerActivity.CUDA]) as prof_p, torch.profiler.record_function(REGION):
            generate(1)
            torch.cuda.synchronize()
        prof_p.export_chrome_trace(str(raw_p))
        prefill = categorize_kernels(read_trace(raw_p))
        raw_p.unlink(missing_ok=True)  # a prefill-only trace, not published
        full = categorize_kernels(full_events)
        cats = set(full["kernels_ms"]) | set(prefill["kernels_ms"])
        decode = {
            "gpu_busy_ms": (full["gpu_busy_ms"] - prefill["gpu_busy_ms"]) / steps,
            "kernels_ms": {c: (full["kernels_ms"].get(c, 0) - prefill["kernels_ms"].get(c, 0)) / steps for c in cats},
            "top": sorted(((n, (full["by_name"].get(n, 0) - prefill["by_name"].get(n, 0)) / steps)
                           for n in set(full["by_name"]) | set(prefill["by_name"])), key=lambda kv: -kv[1])[:8],
        }  # fmt: skip
        prefill["top"] = sorted(prefill["by_name"].items(), key=lambda kv: -kv[1])[:8]
        prefill.pop("by_name", None)
        kernels = {"prefill": prefill, "decode_step": decode}

    raw = out / "device_trace_host.json"
    with (
        profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof,
        torch.profiler.record_function(REGION),
    ):
        generate()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(raw))
    from tperf.memory.kernel_provenance import annotate, graph_tags, loaded_kernels
    from tperf.memory.kernel_timeline import write_activity

    with raw.open() as stream:
        capture = json.load(stream)
    events = capture["traceEvents"]
    attribution = gap_attribution(events)
    loaded, registry_status = loaded_kernels()
    annotations = {}
    if graph_capture and graph_capture["status"] == "enabled":
        annotations = graph_tags()
    provenance = {
        **annotate(events, loaded, annotations),
        "registry": registry_status,
        "loaded": [{k: v for k, v in entry.items() if k != "directory"} for entry in loaded],
        "graph_capture": graph_capture,
        "hub_graph_nodes": sum(bool(a.get("Hub caller")) for a in annotations.values()),
    }
    capture["kernelProvenance"] = provenance
    with gzip.open(out / "device_trace_host.json.gz", "wt", compresslevel=6) as stream:
        json.dump(capture, stream, separators=(",", ":"))
    raw.unlink()
    write_activity(capture, out)
    return {
        "syncs": syncs,
        "idle": idle,
        "attribution": attribution,
        "kernels": kernels,
        "kernel_provenance": provenance,
    }


# ------------------------------------------------------------------------------------------------------------ findings


STALL_IDLE_SHARE = 0.10  # the GPU idle this share of the generation...
STALL_SYNCS_PER_TOKEN = 0.5  # ...with the host blocking on it this often: the GPU waits for Python


def device_findings(device: dict | None) -> tuple[list[tuple[str, str, str]], list[str]]:
    """The checks on the device pass, shaped like tperf.memory.report.findings: ([(level, title, detail)], passed)."""
    if not device:
        return [], []
    idle, syncs = device.get("idle"), device.get("syncs") or {}
    if not idle:
        return [], []
    share, per_token = idle["idle_share"], syncs.get("per_token") or 0.0
    top = next((s for s in syncs.get("sites") or [] if s["area"] != "benchmark tool"), None)
    # name only transformers code: inductor's generated files and torch internals are not something to act on
    functions = (device.get("attribution") or {}).get("functions") or []
    funcs = ", ".join([f["function"] for f in functions if f["function"].startswith("transformers/")][:3])
    after = f" While it idles, the host runs {funcs}." if funcs else ""
    if share >= STALL_IDLE_SHARE and per_token >= STALL_SYNCS_PER_TOKEN and top:
        return [("warn", f"The GPU waits for Python: idle {share:.0%} of the generation, "
                 f"{per_token:.1f} host sync(s) per token",
                 f"The host blocks on the device at {top['site']} ({top['count']} times), so the GPU runs dry and "
                 f"waits {idle['idle_ms_per_token']:.2f} ms per token for the host's next launches.{after} Defer or "
                 "remove the sync, so the host queues the next step while the GPU runs this one.")], []  # fmt: skip
    if share >= STALL_IDLE_SHARE:
        return [("info", f"The GPU is idle {share:.0%} of the generation, with no sync to blame",
                 f"The host does not launch fast enough ({idle['idle_ms_per_token']:.2f} ms idle per token).{after} "
                 "Less Python per step, or CUDA graphs, would feed it.")], []  # fmt: skip
    return [], [f"GPU busy {1 - share:.0%} of the generation ({per_token:.1f} host syncs per token cost little)"]
