"""Build report.html from a `tperf memory profile` directory: one static, self-contained page.

    python -m tperf.memory.report <profile dir>
    tperf memory report <profile dir>

Reads profile.json (phase counters, the model's tensors), gpu_snapshot.pickle (the CUDA allocator's history),
host.memray.bin (memray) and python_summary.json (py-spy, tperf.common.pystacks), each optional. Shows, per device:
memory over time by category with the phase boundaries, then what held memory at the peak, grouped by the code that
allocated it, with its stack. With a python pass, also writes time.html (where sampled host time went, per phase) and
links it. Also writes host-flamegraph.html (memray's own) next to it when memray is installed.

Only the standard library is needed for the GPU part; the host part imports memray.
"""

import argparse
import html
import json
import pickle
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote, urlsplit

from tperf.common import firefox_profile
from tperf.memory import kernel_timeline


MB = 1024**2
MAX_POINTS = 1200  # timeline points per chart
TOP_SITES = 30

# Categories of a GPU allocation, decided from its stack (first match wins)
CATEGORIES = (
    "weights & buffers",
    "KV cache",
    "compile & CUDA graphs",
    "activations & temporaries",
    "before recording",
)
COLORS = {
    "weights & buffers": "var(--c1)",
    "KV cache": "var(--c2)",
    "compile & CUDA graphs": "var(--c3)",
    "activations & temporaries": "var(--c4)",
    "before recording": "var(--c5)",
}


# ---------------------------------------------------------------------------------------------------------------- GPU


def _frames(entry: dict) -> list[dict]:
    return entry.get("frames") or []


# Frames of the benchmark tool itself (runner, phase markers): not what a reader is looking for, so stacks and
# allocation sites skip them
HIDDEN_PATHS = ("/tperf/",)


def visible(frames: list[dict]) -> list[dict]:
    return [f for f in frames if not any(h in f.get("filename", "") for h in HIDDEN_PATHS)]


def visible_host(frames: list[tuple]) -> list[tuple]:
    return [f for f in frames if not any(h in f[1] for h in HIDDEN_PATHS)]


def strip_hidden_frames(snapshot: dict) -> dict:
    """The snapshot without benchmark-tool frames (in place), for publishing."""
    for seg in snapshot.get("segments", []):
        if "frames" in seg:
            seg["frames"] = visible(seg["frames"])
        for block in seg.get("blocks", []):
            if "frames" in block:
                block["frames"] = visible(block["frames"])
    for trace in snapshot.get("device_traces", []):
        for ev in trace:
            if "frames" in ev:
                ev["frames"] = visible(ev["frames"])
    return snapshot


def short_path(filename: str) -> str:
    for anchor in ("/transformers/", "/tperf/", "/torch/", "/site-packages/"):
        if anchor in filename:
            head = anchor.strip("/") if anchor != "/site-packages/" else ""
            rest = filename.rsplit(anchor, 1)[1]
            return f"{head}/{rest}" if head else rest
    return filename.rsplit("/", 1)[-1]


def frame_label(frame: dict) -> str:
    return f"{short_path(frame.get('filename', '?'))}:{frame.get('line', '?')} {frame.get('name', '?')}"


LOAD_PHASE = 0  # allocations between the first marker ("start") and the second ("loaded")


def gpu_category(frames: list[dict], phase: int | None = None) -> str:
    """What an allocation is, from its stack and the phase it was made in. Loading runs partly in worker threads whose
    stacks do not reach from_pretrained, so everything allocated during the load phase counts as the model's."""
    files = [f.get("filename", "") for f in frames]
    names = [f.get("name", "") for f in frames]
    if not frames:
        return "before recording"
    if any(fn.endswith("cache_utils.py") or ("continuous_batching" in fn and "cache" in fn) for fn in files):
        return "KV cache"
    if phase == LOAD_PHASE or "from_pretrained" in names or any(fn.endswith("core_model_loading.py") for fn in files):
        return "weights & buffers"
    if any("/_inductor/" in fn or "cudagraph" in fn or "/_dynamo/" in fn for fn in files):
        return "compile & CUDA graphs"
    return "activations & temporaries"


def gpu_site(frames: list[dict]) -> str:
    """The line responsible for an allocation: the innermost transformers frame, else the innermost Python frame
    outside torch, else the innermost frame."""
    if not frames:
        return "(allocated before recording started)"
    frames = visible(frames)
    if not frames:
        return "(benchmark harness)"
    for f in frames:
        if "/transformers/" in f.get("filename", ""):
            return frame_label(f)
    for f in frames:
        fn = f.get("filename", "")
        if fn.endswith(".py") and "/torch/" not in fn:
            return frame_label(f)
    return frame_label(frames[0])


def _block_addresses(snapshot: dict) -> dict[int, dict]:
    """Blocks live when the snapshot was taken, by address (a block's address is its segment's plus the sizes of the
    blocks before it)."""
    live = {}
    for seg in snapshot.get("segments", []):
        addr = seg.get("address", 0)
        for block in seg.get("blocks", []):
            if block.get("state") == "active_allocated":
                live[block.get("address", addr)] = block
            addr += block.get("size", 0)
    return live


def analyze_gpu(snapshot: dict, marker_function: str, marker_unit: int, device: int = 0) -> dict:
    """Replay the allocator's trace: allocated and reserved bytes over time, by category, and what is live at the peak.

    Allocations made before recording started and still live at the end (from the snapshot's segments) are counted
    from the start as `before recording`. Phase boundaries are the marker allocations (profile.MARKER_FUNCTION).
    """
    traces = snapshot.get("device_traces") or []
    events = traces[device] if len(traces) > device else []
    end_live = _block_addresses(snapshot)
    reserved_end = sum(s.get("total_size", 0) for s in snapshot.get("segments", []) if s.get("device", 0) == device)

    def is_marker(ev: dict) -> bool:
        return any(f.get("name") == marker_function for f in _frames(ev))

    # Pass 1: which allocations of the trace are still live at its end, and the net reserve change
    live: dict[int, int] = {}
    reserved_delta = 0
    for ev in events:
        action, addr, size = ev.get("action"), ev.get("addr"), ev.get("size", 0)
        if action == "alloc":
            live[addr] = size
        elif action == "free_completed":
            live.pop(addr, None)
        elif action in ("segment_alloc", "segment_map"):
            reserved_delta += size
        elif action in ("segment_free", "segment_unmap"):
            reserved_delta -= size
    baseline = {addr: b for addr, b in end_live.items() if addr not in live}

    def initial_state() -> dict[int, tuple[int, str, list[dict]]]:
        return {addr: (b.get("size", 0), gpu_category(_frames(b)), _frames(b)) for addr, b in baseline.items()}

    phase = [-1]  # index of the last marker seen
    markers: set[int] = set()  # live marker allocations, left out of every total

    def apply(state: dict, ev: dict) -> tuple[int, str] | None:
        """Apply an alloc/free to the live set; return (signed size, category) of the change."""
        action, addr = ev.get("action"), ev.get("addr")
        if action == "alloc" and is_marker(ev):
            phase[0] = round(ev.get("size", 0) / marker_unit) - 1
            markers.add(addr)
            return None
        if action == "free_completed" and addr in markers:
            markers.discard(addr)
            return None
        if action == "alloc":
            frames = _frames(ev)
            cat = gpu_category(frames, phase[0])
            state[addr] = (ev.get("size", 0), cat, frames)
            return ev.get("size", 0), cat
        if action == "free_completed":
            item = state.pop(addr, None)
            if item is None:
                return 0, ""  # its alloc fell out of the ring buffer
            return -item[0], item[1]
        return None

    # Pass 2: totals per event, and the peak
    state = initial_state()
    phase[0] = -1
    by_cat = defaultdict(int)
    for size, cat, _ in state.values():
        by_cat[cat] += size
    allocated = sum(by_cat.values())
    reserved = max(reserved_end - reserved_delta, allocated)
    use_time = bool(events) and all("time_us" in ev for ev in events)
    t0 = events[0]["time_us"] if use_time else 0

    def x_of(i: int, ev: dict) -> float:
        return (ev["time_us"] - t0) / 1e6 if use_time else float(i)

    xs, alloc_series, reserved_series = [], [], []
    cat_series: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    # One point per bin of the x axis (time, or event index without timestamps): the bin's highest allocated total,
    # so no spike is averaged away; a bin without events repeats the state the previous one ended in
    span = (x_of(len(events) - 1, events[-1]) if events else 0.0) or 1.0
    bins: list[tuple | None] = [None] * MAX_POINTS
    start_state = (allocated, reserved, dict(by_cat))
    ends: list[tuple | None] = [None] * MAX_POINTS
    peak = {"bytes": allocated, "index": -1, "x": None}
    unknown_frees = 0
    phase_x: list[tuple[int, float]] = []

    for i, ev in enumerate(events):
        action, size = ev.get("action"), ev.get("size", 0)
        if action == "alloc" and is_marker(ev):
            phase_x.append((round(size / marker_unit) - 1, x_of(i, ev)))
        change = apply(state, ev)
        if change is not None:
            if change == (0, ""):
                unknown_frees += 1
            else:
                by_cat[change[1]] += change[0]
                allocated += change[0]
        elif action in ("segment_alloc", "segment_map"):
            reserved += size
        elif action in ("segment_free", "segment_unmap"):
            reserved -= size
        if allocated > peak["bytes"]:
            peak = {"bytes": allocated, "index": i, "x": x_of(i, ev)}
        b = min(MAX_POINTS - 1, int(x_of(i, ev) / span * MAX_POINTS))
        if bins[b] is None or allocated > bins[b][0]:
            bins[b] = (allocated, reserved, dict(by_cat))
        ends[b] = (allocated, reserved, dict(by_cat))

    previous = start_state
    for b in range(MAX_POINTS if events else 0):
        point = bins[b] if bins[b] is not None else previous
        if bins[b] is not None:
            previous = ends[b]
        xs.append(b * span / MAX_POINTS)
        alloc_series.append(point[0])
        reserved_series.append(point[1])
        for c in CATEGORIES:
            cat_series[c].append(point[2].get(c, 0))

    # Pass 3: the live set at the peak
    state = initial_state()
    phase[0] = -1
    for ev in events[: peak["index"] + 1]:
        apply(state, ev)
    sites: dict[tuple[str, str], dict] = {}
    peak_by_cat = defaultdict(int)
    for size, cat, frames in state.values():
        peak_by_cat[cat] += size
        key = (gpu_site(frames), cat)
        s = sites.setdefault(key, {"site": key[0], "category": cat, "bytes": 0, "count": 0, "largest": 0, "stack": []})
        s["bytes"] += size
        s["count"] += 1
        if size > s["largest"]:
            s["largest"], s["stack"] = size, [frame_label(f) for f in visible(frames)[:25]]
    return {
        "events": len(events),
        # Frees of allocations the trace never saw: the ring buffer wrapped, and the start of the run is missing
        "truncated": unknown_frees > 0,
        "time_axis": use_time,
        "x": xs,
        "allocated": alloc_series,
        "reserved": reserved_series,
        "by_category": cat_series,
        "peak_bytes": peak["bytes"],
        "peak_x": peak.get("x"),
        "peak_by_category": dict(peak_by_cat),
        "peak_sites": sorted(sites.values(), key=lambda s: -s["bytes"]),
        "phases": [list(p) for p in phase_x],
        "baseline_bytes": sum(b.get("size", 0) for b in baseline.values()),
    }


def gpu_summary(snapshot: dict, marker_function: str, marker_unit: int) -> dict:
    """What the report needs from a snapshot, small enough to keep and publish (the snapshot is hundreds of MB)."""
    return analyze_gpu(snapshot, marker_function, marker_unit)


# --------------------------------------------------------------------------------------------------------------- host


def host_site(frames: list[tuple]) -> str:
    """memray frames are (function, file, line), innermost first."""
    frames = visible_host(frames)
    for fn, file, line in frames:
        if "/transformers/" in file:
            return f"{short_path(file)}:{line} {fn}"
    for fn, file, line in frames:
        if file.endswith(".py") and "/torch/" not in file and "/memray/" not in file:
            return f"{short_path(file)}:{line} {fn}"
    for fn, file, line in frames:
        if file.endswith(".py"):
            return f"{short_path(file)}:{line} {fn}"
    if frames:
        fn, file, line = frames[0]
        return f"{short_path(file)}:{line} {fn}"
    return "(no stack)"


def host_phase(frames: list[tuple]) -> str:
    names = {fn for fn, _, _ in frames}
    if "from_pretrained" in names:
        return "load"
    if names & {"generate", "generate_batch", "time_generate"}:
        return "generation"
    return "other"


def allocator_name(allocator) -> str:
    try:
        from memray import AllocatorType

        return AllocatorType(allocator).name.lower()
    except Exception:
        return getattr(allocator, "name", str(allocator)).lower()


def analyze_host(path: Path) -> dict:
    from memray import FileReader

    reader = FileReader(str(path))
    meta = reader.metadata
    native = getattr(meta, "has_native_traces", False)
    snaps = list(reader.get_memory_snapshots())
    step = max(1, len(snaps) // MAX_POINTS)
    pts = [max(snaps[i : i + step], key=lambda s: s.rss) for i in range(0, len(snaps), step)]
    sites: dict[tuple[str, str], dict] = {}
    by_allocator = defaultdict(int)
    by_phase = defaultdict(int)
    for rec in reader.get_high_watermark_allocation_records(merge_threads=True):
        try:
            frames = list(rec.hybrid_stack_trace(max_stacks=60) if native else rec.stack_trace(max_stacks=60))
        except Exception:
            frames = list(rec.stack_trace(max_stacks=60))
        allocator = allocator_name(rec.allocator)
        by_allocator[allocator] += rec.size
        phase = host_phase(frames)
        by_phase[phase] += rec.size
        site = host_site(frames)
        kind = "mmap" if allocator == "mmap" else "heap"
        s = sites.setdefault((site, kind), {"site": site, "kind": kind, "category": phase, "bytes": 0, "count": 0,
                                            "largest": 0, "allocators": set(), "stack": []})  # fmt: skip
        s["bytes"] += rec.size
        s["count"] += rec.n_allocations
        s["allocators"].add(allocator)
        if rec.size > s["largest"]:
            s["largest"], s["stack"] = (
                rec.size,
                [f"{short_path(f)}:{ln} {fn}" for fn, f, ln in visible_host(frames)[:25]],
            )
    for s in sites.values():
        s["allocators"] = sorted(s["allocators"])
    ordered = sorted(sites.values(), key=lambda s: -s["bytes"])
    start_ms = meta.start_time.timestamp() * 1e3
    return {
        "peak_bytes": meta.peak_memory,
        "total_allocations": meta.total_allocations,
        "native": native,
        "start_ms": start_ms,
        "x": [(p.time - start_ms) / 1e3 for p in pts],
        "rss": [p.rss for p in pts],
        "heap": [p.heap for p in pts],
        "by_allocator": dict(by_allocator),
        "by_phase": dict(by_phase),
        # mmap is mostly mapped files (safetensors) and the CUDA driver's own mappings: address space, resident only
        # where touched; the rest is the heap
        "heap_sites": [s for s in ordered if s["kind"] == "heap"],
        "mmap_sites": [s for s in ordered if s["kind"] == "mmap"],
    }


def memray_flamegraph(path: Path, out: Path) -> bool:
    out.unlink(missing_ok=True)
    rc = subprocess.run([sys.executable, "-m", "memray", "flamegraph", "-f", "-o", str(out), str(path)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode  # fmt: skip
    return rc == 0 and out.exists()


# --------------------------------------------------------------------------------------------------------------- HTML


def esc(x: object) -> str:
    return html.escape(str(x))


# A frame label is "<path>:<line> <function>" (an allocation site, a line py-spy sampled) or "<function> (<path>)" (a
# function on the stack); <path> as short_path writes it. Frames of transformers and torch link to their source on
# GitHub at the commit (transformers) or release tag (torch) the run used, so the links stay valid.
LINE_LABEL = re.compile(r"(?P<path>(?:transformers|torch)/\S+\.py):(?P<line>\d+) .+")
FUNCTION_LABEL = re.compile(r".+ \((?P<path>(?:transformers|torch)/\S+\.py)\)")


def code_refs(profile: dict) -> dict[str, str]:
    """The GitHub tree of each linkable source: {"transformers": its commit, "torch": its release tag}, when known."""
    refs = {}
    commit = str(profile.get("commit_id") or "")
    if re.fullmatch(r"[0-9a-f]{40}", commit):  # a full hash only: a short one may stop resolving
        refs["transformers"] = f"https://github.com/huggingface/transformers/blob/{commit}/src/"
    torch = ((profile.get("versions") or {}).get("torch") or "").split("+")[0]
    if re.fullmatch(r"\d+\.\d+\.\d+", torch):  # a release (a nightly has no tag)
        refs["torch"] = f"https://github.com/pytorch/pytorch/blob/v{torch}/"
    return refs


def code_url(label: str, refs: dict[str, str]) -> str | None:
    match = LINE_LABEL.fullmatch(label) or FUNCTION_LABEL.fullmatch(label)
    if not match:
        return None
    path = match["path"]
    base = refs.get(path.split("/", 1)[0])
    if not base:
        return None
    line = match.groupdict().get("line")
    return base + path + (f"#L{line}" if line else "")


def code(label: str, refs: dict[str, str] | None = None) -> str:
    """<code>label</code>, linked to its source on GitHub when it is a transformers or torch frame."""
    url = code_url(label, refs or {})
    if not url:
        return f"<code>{esc(label)}</code>"
    return f"<a href='{esc(url)}' target='_blank' rel='noopener'><code>{esc(label)}</code></a>"


def fmt_mb(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "–"
    if abs(value) >= 1024:
        return f"{value / 1024:,.2f} GB"
    return f"{value:,.{digits}f} MB"


def fmt_bytes(value: float | None) -> str:
    return "–" if value is None else fmt_mb(value / MB, 1 if abs(value) < 10 * MB else 0)


def _nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    import math

    exp = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if m * exp >= v:
            return m * exp
    return 10 * exp


def area_chart(xs: list[float], layers: list[tuple[str, list[float], str]], lines: list[tuple[str, list[float], str]],
               marks: list[tuple[float, str]], x_label: str, peak: tuple[float, float] | None = None) -> str:  # fmt: skip
    """Stacked areas (bytes) plus overlay lines, with vertical phase marks. Inline SVG, sized by its viewBox."""
    if not xs:
        return '<p class="muted">No samples.</p>'
    w, h, ml, mr, mt, mb = 960, 300, 64, 16, 14, 34
    pw, ph = w - ml - mr, h - mt - mb
    x0, x1 = min(xs), max([*xs, *(x for x, _ in marks)])  # a mark at the very end stays in range
    if x1 == x0:
        x1 = x0 + 1
    stacked_top = [sum(layer[1][i] for layer in layers) for i in range(len(xs))]
    ymax = _nice_max(max([*stacked_top, *(max(v) for _, v, _ in lines if v), 1]) / MB) * MB

    def sx(x: float) -> float:
        return ml + (x - x0) / (x1 - x0) * pw

    def sy(y: float) -> float:
        return mt + ph - y / ymax * ph

    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="memory over time">']
    for k in range(5):
        y = ymax * k / 4
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 8}" y="{sy(y) + 4:.1f}" class="tick" text-anchor="end">{esc(fmt_bytes(y))}</text>')
    for k in range(6):
        x = x0 + (x1 - x0) * k / 5
        out.append(f'<text x="{sx(x):.1f}" y="{h - 12}" class="tick" text-anchor="middle">{x:,.1f}</text>')
    out.append(f'<text x="{w - mr}" y="{h - 1}" class="tick" text-anchor="end">{esc(x_label)}</text>')
    base = [0.0] * len(xs)
    for name, values, color in layers:
        top = [b + v for b, v in zip(base, values)]
        pts = [f"{sx(x):.1f},{sy(t):.1f}" for x, t in zip(xs, top)]
        pts += [f"{sx(x):.1f},{sy(b):.1f}" for x, b in reversed(list(zip(xs, base)))]
        out.append(f'<polygon points="{" ".join(pts)}" style="fill:{color}" class="area"><title>{esc(name)}</title>'
                   "</polygon>")  # fmt: skip
        base = top
    for name, values, color in lines:
        pts = " ".join(f"{sx(x):.1f},{sy(v):.1f}" for x, v in zip(xs, values))
        out.append(f'<polyline points="{pts}" style="stroke:{color}" class="line"><title>{esc(name)}</title>'
                   "</polyline>")  # fmt: skip
    taken: list[tuple[float, float, int]] = []  # (left, right, row) of the labels placed so far
    for x, label in sorted(marks):
        if x0 <= x <= x1:
            out.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{mt}" y2="{mt + ph}" class="mark"/>')
            width = 6.5 * len(label) + 4  # 11px text, roughly
            right = sx(x) > w - mr - width  # a label near the right edge goes on the left of its line
            left_px = sx(x) - width if right else sx(x)
            # Labels of phases close together go on the next row down instead of on top of each other
            row = 0
            while any(r == row and left_px < b and a < left_px + width for a, b, r in taken):
                row += 1
            taken.append((left_px, left_px + width, row))
            tx, anchor = (sx(x) - 4, "end") if right else (sx(x) + 4, "start")
            out.append(
                f'<text x="{tx:.1f}" y="{mt + 10 + 13 * row}" class="mark-label" text-anchor="{anchor}">'
                f"{esc(label)}</text>"
            )
    if peak is not None and peak[0] is not None:
        px, py = sx(peak[0]), sy(peak[1])
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" class="peak"><title>peak {esc(fmt_bytes(peak[1]))}'
                   "</title></circle>")  # fmt: skip
    out.append("</svg>")
    return "".join(out)


def legend(items: list[tuple[str, str, str]]) -> str:
    return (
        '<div class="legend">'
        + "".join(f'<span><i style="background:{c}" class="{cls}"></i>{esc(n)}</span>' for n, c, cls in items)
        + "</div>"
    )


def bars(items: dict[str, float], total: float, colors: dict[str, str] | None = None, unit_bytes: bool = True) -> str:
    rows = []
    for name, value in sorted(items.items(), key=lambda kv: -kv[1]):
        if value <= 0:
            continue
        pct = value / total * 100 if total else 0
        color = (colors or {}).get(name, "var(--accent)")
        shown = fmt_bytes(value) if unit_bytes else fmt_mb(value)
        rows.append(
            f'<div class="bar-row"><span class="bar-name">{esc(name)}</span>'
            f'<span class="bar-track"><span class="bar-fill" style="width:{pct:.1f}%;background:{color}"></span></span>'
            f'<span class="bar-val">{esc(shown)} <small>{pct:.0f}%</small></span></div>'
        )
    return "".join(rows) or '<p class="muted">Nothing recorded.</p>'


def sites_table(sites: list[dict], total: float, show_allocators: bool = False, refs: dict | None = None) -> str:
    rows = []
    for s in sites[:TOP_SITES]:
        stack = "\n".join(code(line, refs) for line in s["stack"])
        extra = f"<td>{esc(', '.join(s['allocators']))}</td>" if show_allocators else ""
        pct = s["bytes"] / total * 100 if total else 0
        rows.append(
            f"<tr><td class='num'>{esc(fmt_bytes(s['bytes']))}</td><td class='num'>{pct:.1f}%</td>"
            f"<td class='num'>{s['count']:,}</td><td>{esc(s['category'])}</td>{extra}"
            f"<td><details><summary>{code(s['site'], refs)}</summary><pre>{stack}</pre></details></td></tr>"
        )
    more = f"<p class='muted'>{len(sites) - TOP_SITES} smaller sites not shown.</p>" if len(sites) > TOP_SITES else ""
    head = "<th>Allocator</th>" if show_allocators else ""
    return (
        "<div class='table-wrap'><table><thead><tr><th class='num'>Live at peak</th><th class='num'>Share</th>"
        f"<th class='num'>Blocks</th><th>Category</th>{head}<th>Allocated at (click for the stack)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>{more}"
    )


def phase_table(marks: list[dict]) -> str:
    if len(marks) < 2:
        return ""
    rows = []
    for prev, cur in zip(marks, marks[1:]):
        h0, h1 = prev.get("host") or {}, cur.get("host") or {}
        d1 = cur.get("device") or {}

        def delta(key: str) -> str:
            if h0.get(key) is None or h1.get(key) is None:
                return "–"
            return fmt_mb((h1[key] - h0[key]) / MB, 1)

        rows.append(
            f"<tr><td>{esc(prev['name'])} → {esc(cur['name'])}</td>"
            f"<td class='num'>{(cur['time_ms'] - prev['time_ms']) / 1e3:,.1f} s</td>"
            f"<td class='num'>{esc(fmt_mb(d1.get('allocated_mb')))}</td>"
            f"<td class='num'>{esc(fmt_mb(d1.get('peak_reserved_mb')))}</td>"
            f"<td class='num'>{esc(fmt_mb(cur.get('process_gpu_mb')))}</td>"
            f"<td class='num'>{esc(fmt_mb(h1.get('rss_anon_mb')))}</td>"
            f"<td class='num'>{esc(fmt_mb(h1.get('rss_file_mb')))}</td>"
            f"<td class='num'>{esc(delta('read_bytes'))}</td><td class='num'>{esc(delta('rchar'))}</td></tr>"
        )
    return (
        "<div class='table-wrap'><table><thead><tr><th>Phase</th><th class='num'>Wall time*</th>"
        "<th class='num'>GPU allocated after</th><th class='num'>GPU reserved peak†</th>"
        "<th class='num'>GPU, whole process (NVML)</th><th class='num'>Host RSS anon</th>"
        "<th class='num'>Host RSS file-backed</th><th class='num'>Read from disk</th><th class='num'>Read, any source</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        "<p class='note'>* Recording slows allocations down: these durations are not benchmark timings. "
        "† Since recording started (peaks are not reset between phases here). "
        "<em>Read from disk</em>: bytes fetched from storage for this process, through read calls or page faults on "
        "mapped files (safetensors); about the model's size means a cold load, about zero means the page cache served "
        "it. <em>Read, any source</em> counts read calls only, so it misses mapped files. Host columns come from the "
        "host pass, device columns are unaffected by it.</p>"
    )


def tile(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="tile"><div class="tile-label">{esc(label)}</div><div class="tile-value">{esc(value)}</div>'
        + (f'<div class="tile-sub">{esc(sub)}</div>' if sub else "")
        + "</div>"
    )


# Colours as tokens: standalone pages define them (light and dark); a host page maps them onto its own (SITE_TOKENS)
TOKENS = """
:root{--bg:#fbfbfa;--panel:#fff;--text:#1d1d1f;--muted:#6b6b70;--line:#e4e4e7;--grid:#ececef;--accent:#3b6fd8;
--c1:#3b6fd8;--c2:#d9822b;--c3:#8a5cd1;--c4:#2a9d8f;--c5:#9a9aa1;--peak:#d1495b;--code:#f3f3f5}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141416;--panel:#1c1c1f;--text:#ececef;
--muted:#9c9ca3;--line:#2e2e33;--grid:#26262b;--accent:#6e9bf0;--c1:#6e9bf0;--c2:#f0a35e;--c3:#b08ef0;--c4:#4fc3b4;
--c5:#77777f;--peak:#f0717f;--code:#232327}}
:root[data-theme="dark"]{--bg:#141416;--panel:#1c1c1f;--text:#ececef;--muted:#9c9ca3;--line:#2e2e33;--grid:#26262b;
--accent:#6e9bf0;--c1:#6e9bf0;--c2:#f0a35e;--c3:#b08ef0;--c4:#4fc3b4;--c5:#77777f;--peak:#f0717f;--code:#232327}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.mem{max-width:1100px;margin:0 auto;padding:28px 16px 64px}
"""
# Inside a page that has --bg, --panel, --fg, --muted, --line, --accent, --hover and --bad (the Transformers CI
# dashboard): mid-tone series colours that read on light and dark
SITE_TOKENS = """
.mem{--text:var(--fg);--grid:var(--line);--code:var(--hover);--peak:var(--bad);
--c1:#5b8def;--c2:#e8964a;--c3:#a07ae6;--c4:#3fb3a4;--c5:#8d8d96}
"""
RULES = """
.mem h1{font-size:22px;margin:0 0 4px}.mem h2{font-size:17px;margin:36px 0 10px}
.mem h3{font-size:14px;margin:20px 0 8px;color:var(--muted);font-weight:600}
.mem .muted,.mem .note{color:var(--muted)}.mem .note{font-size:12.5px}
.mem code,.mem pre{font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.mem pre{background:var(--code);padding:10px;border-radius:6px;overflow-x:auto;margin:6px 0}
.mem .meta{color:var(--muted);font-size:13px}.mem .meta code{color:var(--text)}
.mem .error{border:1px solid var(--peak);color:var(--peak);padding:8px 12px;border-radius:6px;margin:12px 0}
.mem .tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin-top:18px}
.mem .tile{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.mem .tile-label{font-size:12px;color:var(--muted)}.mem .tile-value{font-size:20px;font-weight:600;margin-top:2px}
.mem .tile-sub{font-size:12px;color:var(--muted)}
.mem .card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
.mem .chart{width:100%;height:auto;display:block}.mem .grid{stroke:var(--grid)}
.mem .tick{fill:var(--muted);font-size:11px}.mem .area{opacity:.85}
.mem .line{fill:none;stroke-width:1.5;stroke-dasharray:4 3}.mem .mark{stroke:var(--muted);stroke-dasharray:2 3}
.mem .mark-label{fill:var(--muted);font-size:11px}.mem .peak{fill:var(--peak)}
.mem .legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;margin:4px 0 8px}
.mem .legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.mem .legend i.dash{height:0;border-top:2px dashed;background:none!important;width:14px;vertical-align:3px}
.mem .bar-row{display:grid;grid-template-columns:minmax(120px,260px) 1fr 130px;gap:10px;align-items:center;
margin:4px 0;font-size:13px}.mem .bar-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mem .bar-track{background:var(--grid);border-radius:3px;height:10px;overflow:hidden}
.mem .bar-fill{display:block;height:100%}.mem .bar-val{text-align:right;font-variant-numeric:tabular-nums}
.mem .bar-val small{color:var(--muted)}.mem .cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:760px){.mem .cols{grid-template-columns:1fr}.mem .bar-row{grid-template-columns:110px 1fr 100px}}
.mem .table-wrap{overflow-x:auto}.mem table{border-collapse:collapse;width:100%;font-size:13px}
.mem th,.mem td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top;
white-space:normal}.mem th{color:var(--muted);font-weight:600;font-size:12px}
.mem .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.mem summary{cursor:pointer}
.mem summary code{white-space:normal;word-break:break-all}.mem a{color:var(--accent)}
.mem .findings{border:1px solid var(--line);border-left:3px solid var(--c2);border-radius:8px;padding:4px 14px 8px;
margin:16px 0;background:var(--panel)}.mem .findings.ok{border-left-color:var(--c4);padding:10px 14px}
.mem .findings h2{margin:8px 0 6px}.mem .findings ul{list-style:none;margin:0;padding:0}
.mem .findings li{display:flex;gap:10px;align-items:flex-start;padding:6px 0;border-top:1px solid var(--line)}
.mem .findings li:first-child{border-top:0}.mem .badge{font-size:11px;border-radius:3px;padding:1px 6px;
margin-top:2px;white-space:nowrap;border:1px solid var(--muted);color:var(--muted)}
.mem .findings li.warn .badge{border-color:var(--c2);color:var(--c2)}
.mem .explore{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.mem .explore a{border:1px solid var(--line);border-radius:6px;padding:8px 12px;text-decoration:none;
background:var(--panel)}.mem .explore small{display:block;color:var(--muted);font-size:12px}
"""


HALF_PRECISION = ("bfloat16", "float16")


def findings(
    profile: dict, gpu: dict | None, host: dict | None, python: dict | None = None
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Things worth a look, from the counters and summaries: ([(level, title, detail)], [checks that passed]).

    Each check is a plain threshold on numbers the report shows; level is "warn" (likely a bug or a regression to
    chase) or "info" (unusual, sometimes expected). Thresholds are deliberately loose: a finding should be worth
    reading on any model."""
    found: list[tuple[str, str, str]] = []
    passed: list[str] = []
    weights = profile.get("weights") or {}
    load = profile.get("load_memory") or {}
    marks = {m["name"]: m for m in profile.get("marks") or []}
    w = weights.get("weights_mb") or 0.0

    def check(name: str, hit: tuple[str, str, str] | None) -> None:
        if hit:
            found.append(hit)
        else:
            passed.append(name)

    # Model tensors in a second dtype: an fp32 norm, router or buffer in a bf16 model doubles its size
    by_dtype = weights.get("by_dtype_mb") or {}
    main = max(by_dtype, key=by_dtype.get) if by_dtype else None
    minor = {d: mb for d, mb in by_dtype.items() if d != main and mb >= max(1.0, 0.01 * w)}
    hit = None
    if minor:
        dtype, mb = max(minor.items(), key=lambda kv: kv[1])
        modules = (weights.get("minor_dtype_modules_mb") or {}).get(dtype) or {}
        where = ", ".join(f"{g} ({fmt_mb(v, 1)})" for g, v in list(modules.items())[:4])
        level = "warn" if main in HALF_PRECISION and dtype in ("float32", "float64") else "info"
        hit = (level, f"{fmt_mb(mb, 1)} of model tensors in {dtype}, the rest in {main}",
               f"In: {where}." if where else "Upcast on load, or kept in full precision on purpose?")  # fmt: skip
    check("model tensors in one dtype", hit)

    cpu = (weights.get("by_device_mb") or {}).get("cpu", 0)
    check("weights on the GPU", ("warn", f"{fmt_mb(cpu, 1)} of model tensors left on the CPU",
          "Offloaded or never moved: every forward copies them, or runs them on the CPU.") if cpu >= 1 else None)  # fmt: skip

    # Host RAM while loading, above what the process held before: about 1× the model is a full copy in host memory
    start_rss = ((marks.get("start") or {}).get("host") or {}).get("rss_mb")
    peak = load.get("load_host_peak_rss_mb")
    hit = None
    if w and start_rss is not None and peak is not None and (peak - start_rss) > 1.5 * w:
        added = peak - start_rss
        hit = ("warn", f"Loading took {fmt_mb(added)} of host RAM at its peak, {added / w:.1f}× the model",
               "Weights materialized in host memory before moving to the GPU (a copy per tensor, or the whole state "
               "dict at once). See the mapped and heap tables below.")  # fmt: skip
    check("host RAM while loading", hit)

    disk = load.get("load_disk_read_mb")
    check("reads while loading", ("warn", f"Loading read {fmt_mb(disk)} from disk, {disk / w:.1f}× the model",
          "Files read more than once, or files the model does not need.")
          if w and disk is not None and disk > 1.5 * w else None)  # fmt: skip

    # Leaks across generations: memory_metrics flushes the cache after each generation, so what stays is held
    first = marks.get("first generation") or {}
    last = marks.get("generations") or {}
    a0, a1 = (first.get("device") or {}).get("allocated_mb"), (last.get("device") or {}).get("allocated_mb")
    check("GPU memory across generations", ("warn", f"{fmt_mb(a1 - a0, 1)} more GPU memory held after the later "
          "generations than after the first", "Something keeps tensors between generate calls (a cache, a "
          "reference in a module attribute).") if a0 is not None and a1 is not None and a1 - a0 > 8 else None)  # fmt: skip
    h0, h1 = (first.get("host") or {}).get("rss_anon_mb"), (last.get("host") or {}).get("rss_anon_mb")
    check("host memory across generations", ("warn", f"Host memory grew by {fmt_mb(h1 - h0)} across the later "
          "generations", "Python or native objects kept between generate calls.")
          if h0 is not None and h1 is not None and h1 - h0 > 64 else None)  # fmt: skip

    device = last.get("device") or (marks.get("error") or {}).get("device") or {}
    retries = device.get("alloc_retries") or 0
    check("allocator retries", ("warn", f"The caching allocator retried {retries} allocation(s)",
          "It had to free its cache to satisfy a request: memory pressure or fragmentation, and slow.")
          if retries else None)  # fmt: skip

    if gpu:
        peak_b = gpu["peak_bytes"]
        reserved = device.get("peak_reserved_mb")
        slack = reserved - peak_b / MB if reserved is not None else None
        check("reserved but unused", ("info", f"{fmt_mb(slack)} reserved but unused at the peak",
              "Fragmentation in the caching allocator: capacity lost before memory runs out "
              "(PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True often recovers it).")
              if slack is not None and slack > max(256, 0.1 * peak_b / MB) else None)  # fmt: skip
        act = [s for s in gpu["peak_sites"] if s["category"] == "activations & temporaries"]
        big = max(act, key=lambda s: s["largest"], default=None)
        check("large temporaries", ("warn", f"One temporary of {fmt_bytes(big['largest'])} at the peak",
              f"Allocated at {big['site']}: a full-size intermediate (attention scores, logits over the whole "
              "sequence, an upcast copy)?")
              if big and big["largest"] / MB > max(256, 0.1 * w) else None)  # fmt: skip
        temps = (gpu.get("peak_by_category") or {}).get("activations & temporaries", 0) / MB
        check("activations vs model size", ("warn", f"Activations and temporaries ({fmt_mb(temps)}) exceed the "
              "model at the peak", "For this batch and length, generation needs more memory than the weights.")
              if w and temps > w else None)  # fmt: skip
        compiled = (gpu.get("peak_by_category") or {}).get("compile & CUDA graphs", 0) / MB
        check("compile and CUDA graph memory", ("info", f"{fmt_mb(compiled)} held by compiled code and CUDA graphs",
              "Static inputs and graph pools; each recompile can add more.")
              if w and compiled > 0.25 * w else None)  # fmt: skip
        check("complete GPU trace", ("warn", "The GPU trace is incomplete (its ring buffer wrapped)",
              "Totals undercount early allocations: rerun with a larger --max-entries.")
              if gpu.get("truncated") else None)  # fmt: skip
    process, reserved_now = last.get("process_gpu_mb"), device.get("reserved_mb")
    outside = process - reserved_now if process is not None and reserved_now is not None else None
    check("GPU memory outside torch", ("info", f"{fmt_mb(outside)} of GPU memory outside torch's allocator",
          "Usually the CUDA context (a few hundred MB): more means library workspaces, another allocator, or a "
          "second context.") if outside is not None and outside > 1024 else None)  # fmt: skip

    time_found, time_passed = time_findings(python, profile.get("device"))
    return found + time_found, passed + time_passed


ONE_LINE_SHARE = 0.25  # one line holding this share of the generation's own time: likely a wait on the GPU


def time_findings(python: dict | None, device: dict | None = None) -> tuple[list[tuple[str, str, str]], list[str]]:
    """The checks on the python pass, for the time report: same shape as findings(). With no device pass, a line
    that holds a large share of the generation is pointed at as a probable wait on the GPU: py-spy alone cannot tell
    a wait from work, so it is a note, which the device pass (tperf.memory.device) replaces with a measurement."""
    gens = python_group(python, "generations")
    if not gens or not gens["seconds"]:
        return [], []
    found: list[tuple[str, str, str]] = []
    passed: list[str] = []
    compiling = gens["by_area"].get("torch.compile", 0)
    if compiling > 0.05 * gens["seconds"]:
        found.append(("warn", f"{compiling:.2f} s of the later generations in torch.compile code",
                      "Recompiling or guard checks after the first generation: a dynamic shape, or a guard that "
                      "changes between calls."))  # fmt: skip
    else:
        passed.append("no compilation in the measured generations")
    workload = gens["seconds"] - gens["by_area"].get("(benchmark tool)", 0)
    top = (gens.get("self") or [None])[0]
    if not (device and device.get("idle")) and top and workload > 0:
        share = top["seconds"] / workload
        if share >= ONE_LINE_SHARE:
            found.append(("info", f"One line holds {share:.0%} of the generation's time: {top['function']}",
                          "If it reads a CUDA tensor on the host (.cpu(), .item(), bool(), .tolist()), this is the "
                          "host waiting for the GPU, which is the GPU's time, not Python's. The cost is then the host "
                          "work after it, while the GPU has nothing queued; the device pass measures that (GPU idle "
                          "share, syncs per token)."))  # fmt: skip
        else:
            passed.append(f"no single line above {ONE_LINE_SHARE:.0%} of the generation")
    return found, passed


def findings_box(profile: dict, gpu: dict | None, host: dict | None, python: dict | None = None) -> str:
    return checks_box(*findings(profile, gpu, host, python))


def checks_box(found: list[tuple[str, str, str]], passed: list[str]) -> str:
    if not found:
        return ("<div class='findings ok'><strong>Nothing unusual.</strong> <span class='muted'>Checked: "
                + esc(", ".join(passed)) + ".</span></div>")  # fmt: skip
    found.sort(key=lambda f: f[0] != "warn")
    items = "".join(
        f"<li class='{esc(level)}'><span class='badge'>{'check' if level == 'warn' else 'note'}</span>"
        f"<div><strong>{esc(title)}</strong><br><span class='muted'>{esc(detail)}</span></div></li>"
        for level, title, detail in found
    )
    return (f"<div class='findings'><h2>Worth a look</h2><ul>{items}</ul>"
            f"<p class='note'>Also checked, nothing found: {esc(', '.join(passed))}.</p></div>")  # fmt: skip


# ------------------------------------------------------------------------------------------------------------- Python

PYTHON_PHASES = ("generations", "first generation", "load", "other")
LOCAL_FIREFOX_JS = Path(__file__).with_name("local_firefox.js").read_text(encoding="utf-8")
TIMELINE_RESIZE_JS = Path(__file__).with_name("timeline_resize.js").read_text(encoding="utf-8")
TIME_RULES = Path(__file__).with_name("time_report.css").read_text(encoding="utf-8")


def python_group(python: dict | None, name: str) -> dict | None:
    return next((g for g in (python or {}).get("groups", []) if g["name"] == name), None)


def time_bars(items: dict[str, float], total: float) -> str:
    rows = []
    for name, sec in sorted(items.items(), key=lambda kv: -kv[1]):
        pct = sec / total * 100 if total else 0
        if sec <= 0:
            continue
        rows.append(
            f'<div class="bar-row"><span class="bar-name">{esc(name)}</span>'
            f'<span class="bar-track"><span class="bar-fill" style="width:{pct:.1f}%;background:var(--accent)"></span>'
            f'</span><span class="bar-val">{sec:,.2f} s <small>{pct:.0f}%</small></span></div>'
        )
    return "".join(rows) or '<p class="muted">Nothing recorded.</p>'


def functions_table(rows: list[dict], total: float, tokens: int | None, what: str, refs: dict | None = None) -> str:
    header = (
        f"<th scope='col'>{esc(what)}</th><th scope='col' class='num'>Share</th>"
        "<th scope='col' class='num'>Sampled time</th>"
        + ("<th scope='col' class='num'>ms / token</th>" if tokens else "")
        + "<th scope='col'>Area</th>"
    )

    def table(entries: list[dict]) -> str:
        body = []
        for row in entries:
            seconds = row["seconds"]
            pct = seconds / total * 100 if total else 0
            per_token = f"<td class='num'>{seconds / tokens * 1e3:,.3f}</td>" if tokens else ""
            body.append(
                f"<tr><td>{code(row['function'], refs)}</td><td class='num'>{pct:.1f}%</td>"
                f"<td class='num'>{seconds:,.3f} s</td>{per_token}<td>{esc(row['area'])}</td></tr>"
            )
        return (
            f"<div class='table-wrap'><table><thead><tr>{header}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>"
        )

    first = 8
    result = table(rows[:first])
    if len(rows) > first:
        result += (
            f"<details class='time-detail'><summary>Show {len(rows) - first} more</summary>"
            f"{table(rows[first:])}</details>"
        )
    return result


def time_choices(name: str, legend: str, items: list[tuple[str, str]], css_class: str = "") -> str:
    """One visible panel per native radio group. Callers escape data in each label and panel."""
    options = []
    for index, (label, panel) in enumerate(items):
        checked = " checked" if index == 0 else ""
        options.append(
            f"<label><input type='radio' name='{name}'{checked}>{label}</label><div class='choice-panel'>{panel}</div>"
        )
    return f"<fieldset class='choices {css_class}'><legend>{legend}</legend>{''.join(options)}</fieldset>"


def firefox_action(profile: str, label: str, view: str) -> str:
    attrs = f"data-firefox-file='{esc(profile)}' data-view='{view}' target='_blank' rel='noopener'"
    if urlsplit(profile).scheme in ("http", "https"):
        viewer = "https://profiler.firefox.com/from-url/" + quote(profile, safe="") + f"/{view}/"
        return f"<a href='{esc(viewer)}' {attrs}>{esc(label)} in Firefox Profiler ↗</a>"
    return (
        f"<a href='https://profiler.firefox.com/' {attrs}>{esc(label)} in Firefox Profiler ↗</a> "
        f"<a href='{esc(profile)}' download>Download {esc(label.lower())}</a>"
    )


def time_actions(links: dict) -> str:
    actions = []
    if profile := links.get("firefox_profile"):
        actions.append(firefox_action(profile, "Host stacks", "flame-graph"))
        if urlsplit(profile).scheme in ("http", "https"):
            actions.append(f"<a href='{esc(profile)}' download>Download Firefox profile</a>")
    if stack := links.get("python_stacks"):
        actions.append(f"<a href='{esc(stack)}' download>Download folded stacks</a>")
    if links.get("memory"):
        actions.append(f"<a href='{esc(links['memory'])}'>Memory report</a>")
    return f"<nav class='report-actions' aria-label='Profile files'>{''.join(actions)}</nav>" if actions else ""


def phase_panel(group: dict, index: int, refs: dict | None) -> str:
    seconds, tokens, wall = group["seconds"], group.get("tokens"), group.get("wall_seconds")
    tiles = [tile("Sampled thread time", f"{seconds:,.2f} s", f"{group['samples']:,} samples")]
    if wall is not None:
        tiles.append(tile("Elapsed wall time", f"{wall:,.2f} s"))
        if tokens:
            tiles.append(tile("Wall time / token", f"{wall / tokens * 1e3:,.2f} ms", f"{tokens:,} generated tokens"))
    areas = group["by_area"]
    all_areas = time_bars(areas, seconds)
    tool = areas.get("(benchmark tool)", 0)
    workload = {area: duration for area, duration in areas.items() if area != "(benchmark tool)"}
    workload_seconds = sum(workload.values())
    if tool and workload_seconds:
        area_view = (
            f"<div class='area-filter'><label><input type='checkbox'> Include benchmark tool "
            f"({tool:,.2f} s)</label><div class='workload-areas'><p class='note'>Share of "
            f"{workload_seconds:,.2f} s sampled in workload code.</p>{time_bars(workload, workload_seconds)}</div>"
            f"<div class='all-areas'><p class='note'>Share of all {seconds:,.2f} s sampled.</p>{all_areas}</div></div>"
        )
    else:
        area_view = f"<p class='note'>Share of all {seconds:,.2f} s sampled.</p>{all_areas}"
    views = [("Code areas", area_view)]
    for key, label, description in (
        ("self", "Self time", "Share of all sampled time at each line."),
        (
            "inclusive",
            "Inclusive time",
            "Share of all sampled time in each function and its callees. Shares can overlap.",
        ),
    ):
        rows = group[key]
        table = functions_table(rows, seconds, tokens, "Line" if key == "self" else "Function", refs) if rows else ""
        note = f"{description} Top {len(rows)} recorded." if rows else "No functions recorded."
        views.append((label, f"<p class='note'>{note}</p>{table}"))
    return f"<div class='tiles'>{''.join(tiles)}</div>" + time_choices(f"hotspots-{index}", "Breakdown", views)


def python_section(python: dict | None, links: dict, *, heading: bool = True) -> str:
    parts = ["<h2>Sampled host time</h2>"] if heading else []
    if not python:
        return "".join(parts) + "<p class='muted'>No python pass. Enable py-spy to collect samples.</p>"
    groups = sorted(python.get("groups", []), key=lambda g: PYTHON_PHASES.index(g["name"])
                    if g["name"] in PYTHON_PHASES else len(PYTHON_PHASES))  # fmt: skip
    options = [
        (
            f"<strong>{esc(g['name'])}</strong><small>{g['seconds']:,.2f} s sampled</small>",
            phase_panel(g, i, links.get("code")),
        )
        for i, g in enumerate(groups)
    ]
    if python.get("native"):
        parts.append("<p class='note'>Python and native frames, including Rust and C/C++ when observed.</p>")
    elif python.get("native_load"):
        parts.append("<p class='note'>Load: Python and native frames (Rust, C/C++), from a separate run of the load "
                     "sampled with native stacks. Other phases: Python frames only.</p>")  # fmt: skip
    if options:
        parts.append(
            time_choices(
                "python-group", "Server thread" if python.get("serve") else "Phase", options, "phase-selector"
            )
        )
    else:
        parts.append("<p class='muted'>No samples recorded.</p>")
    method = (
        f"py-spy sampled threads at {esc(python['rate'])} Hz in a separate run. Sampled time adds across threads "
        "and can exceed wall time. A sample can catch a thread waiting on the GPU. "
        "Folded stacks preserve counts but discard the order of samples."
    )
    if not python.get("native"):
        method += " Native calls are attributed to the calling Python line."
    if python.get("serve"):
        method += " All threads share the measured conversation window and streamed token count, including prefill."
    elif python.get("processors"):
        method += " One group: the whole benchmark, every scenario, warm-up and timed calls alike."
    parts.append(f"<details class='time-method'><summary>How to read these timings</summary><p>{method}</p></details>")
    return "".join(parts)


def device_section(device: dict | None, links: dict) -> str:
    """The device pass (tperf.memory.device): does the GPU wait for Python?"""
    timeline = (
        f"<iframe title='CUDA kernel timeline' class='kernel-timeline' loading='lazy' sandbox='allow-scripts' "
        f"src='{esc(links['kernel_timeline'])}'></iframe>"
        f"<p><a href='{esc(links['kernel_timeline'])}' target='_blank' rel='noopener'>Open full timeline ↗</a></p>"
        if links.get("kernel_timeline")
        else ""
    )
    if not device or not device.get("idle"):
        return timeline
    idle, syncs, attribution = device["idle"], device.get("syncs") or {}, device.get("attribution")
    refs = links.get("code")
    per_token = syncs.get("per_token")
    tiles = [
        tile("GPU idle", f"{idle['idle_share']:.0%}", "of the generation, first kernel to last"),
        tile("Idle per token", f"{idle['idle_ms_per_token']:.2f} ms", f"busy {idle['busy_ms_per_token']:.2f} ms"),
        tile(
            "Host syncs per token",
            "–" if per_token is None else f"{per_token:.2f}",
            f"{syncs.get('workload', 0):,} in one generation",
        ),  # fmt: skip
    ]
    if idle.get("gaps"):
        tiles.append(tile("Gaps between kernels", f"{idle['gap_mean_us']:,.0f} µs",
                          f"mean of {idle['gaps']:,}; p95 {idle['gap_p95_us']:,.0f} µs, max "
                          f"{idle['gap_max_us']:,.0f} µs"))  # fmt: skip
    copies = idle.get("h2d_share", 0) + idle.get("d2h_share", 0)
    if copies >= 0.005:
        tiles.append(tile("Host ↔ GPU copies", f"{copies:.1%}",
                          f"of the window: to GPU {idle['h2d_share']:.1%}, back {idle['d2h_share']:.1%}"))  # fmt: skip
    launch = (attribution or {}).get("launch")
    if launch:
        tiles.append(tile("Launches onto an empty queue", f"{launch['empty_queue_share']:.0%}",
                          f"started < 10 µs after launch; median delay {launch['median_us']:,.0f} µs (traced run: "
                          "an upper bound)"))  # fmt: skip
    busy = 1 - idle["idle_share"]
    parts = [
        "<h2>Does the GPU wait for the host?</h2>",
        f"<div class='activity-key'><span><b>{busy:.1%}</b> GPU busy</span>"
        f"<span><b>{idle['idle_share']:.1%}</b> GPU idle</span></div>"
        f"<div class='activity-track' aria-hidden='true'><span style='width:{busy:.2%}'></span></div>",
        f"<div class='tiles'>{''.join(tiles)}</div>",
        timeline,
        "<details class='time-detail' open><summary>Idle time by gap length</summary>",
        time_bars({k: v / 1e3 for k, v in (idle.get("idle_by_gap_ms") or {}).items()}, idle["idle_ms"] / 1e3),
        "</details>",
    ]
    sites = syncs.get("sites") or []
    if sites:
        body = "".join(
            f"<tr><td class='num'>{s['count']:,}</td><td>{esc(s['area'])}</td><td>{code(s['site'], refs)}"
            + "".join(f"<br><small class='muted'>{esc(f)}</small>" for f in s["stack"][1:4])
            + "</td></tr>"
            for s in sites
        )
        parts.append("<details class='time-detail'><summary>Where the host syncs</summary><div class='table-wrap'><table><thead><tr><th class='num'>Calls"
                     f"</th><th>Area</th><th>Call site, then its callers</th></tr></thead><tbody>{body}</tbody>"
                     "</table></div></details>")  # fmt: skip
    if attribution and attribution.get("functions"):
        body = "".join(
            f"<tr><td class='num'>{f['share']:.0%}</td><td>{esc(f['area'])}</td><td>{code(f['function'], refs)}</td>"
            "</tr>"
            for f in attribution["functions"]
        )
        parts.append(
            "<details class='time-detail'><summary>What the host runs while the GPU idles</summary><p class='note'>Python functions' own time inside the "
            "GPU's idle gaps (10 µs or longer), from a generation traced with Python stacks. The tracer slows the "
            "host down, so only the shares mean something; the rest of the gaps is time outside Python (C++, the "
            "driver).</p><div class='table-wrap'><table><thead><tr><th class='num'>Share of idle</th><th>Area</th>"
            f"<th>Function</th></tr></thead><tbody>{body}</tbody></table></div></details>"
        )
    blocking = (attribution or {}).get("blocking") or {}
    if blocking.get("sites"):
        total = blocking["blocked_ms"]
        body = "".join(
            f"<tr><td class='num'>{b['ms'] / total:.0%}</td><td class='num'>{b['count']:,}</td><td>{esc(b['area'])}"
            f"</td><td>{code(b['site'], refs)}</td></tr>"
            for b in blocking["sites"]
        )
        parts.append(
            "<details class='time-detail'><summary>Where the host blocks on the GPU</summary><p class='note'>The host's synchronizations and copies back "
            "from the GPU in the traced generation, by the Python call site outside torch that made them. Blocking "
            "is the GPU's time showing up on the host: it costs only when the GPU then idles (above).</p>"
            "<div class='table-wrap'><table><thead><tr><th class='num'>Share of blocked time</th><th class='num'>"
            f"Calls</th><th>Area</th><th>Call site</th></tr></thead><tbody>{body}</tbody></table></div></details>"
        )
    if device.get("kernels"):
        parts.append(
            "<details class='time-detail'><summary>Prefill vs decode, by kernel</summary>"
            + render_kernels(device["kernels"])
            + "</details>"
        )
    trace_actions = []
    for key, label in (
        ("device_trace", "GPU kernels"),
        ("device_trace_host", "Host and GPU trace"),
    ):
        if trace := links.get(key):
            trace_actions.append(firefox_action(trace, label, "marker-table"))
            if urlsplit(trace).scheme in ("http", "https"):
                trace_actions.append(f"<a href='{esc(trace)}' download>Download {esc(key)}.json.gz</a>")
    if trace_actions:
        parts.append("<p class='note'>Select a CUDA stream in the trace viewer to inspect individual kernels.</p>")
        parts.append(f"<nav class='report-actions' aria-label='Device traces'>{' '.join(trace_actions)}</nav>")
    parts.append(
        "<details class='time-method'><summary>How GPU activity is measured</summary>"
        "<p>Separate generations measure GPU activity, host synchronizations, and host attribution. "
        "The busy and idle shares cover the interval from the first kernel to the last. "
        "Synchronization counts exclude the benchmark tool. Host stack tracing adds overhead, "
        "so the attribution tables report shares within that traced run.</p></details>"
    )
    return "".join(parts)


def render_kernels(kernels: dict) -> str:
    """Prefill vs one decode step, by kernel category and the largest kernels (tperf.memory.device)."""

    def phase(name: str, p: dict) -> str:
        rows = "".join(
            f"<tr><td>{esc(c)}</td><td class='num'>{p['kernels_ms'].get(c, 0):.3f}</td>"
            f"<td class='num'>{int(p['kernels_n'][c]) if p.get('kernels_n', {}).get(c) is not None else ''}</td></tr>"
            for c in sorted(p["kernels_ms"], key=lambda c: -p["kernels_ms"][c])
        )
        top = "".join(f"<tr><td>{esc(n)}</td><td class='num'>{ms:.3f}</td></tr>" for n, ms in (p.get("top") or [])[:6])
        return (f"<h4>{esc(name)} — GPU busy {p['gpu_busy_ms']:.3f} ms</h4>"
                "<div class='table-wrap'><table><thead><tr><th>Kernel category</th><th class='num'>ms</th>"
                f"<th class='num'>count</th></tr></thead><tbody>{rows}</tbody></table></div>"
                + ("<div class='table-wrap'><table><thead><tr><th>Top kernels</th><th class='num'>ms</th></tr>"
                   f"</thead><tbody>{top}</tbody></table></div>" if top else ""))  # fmt: skip

    return (
        "<p class='note'>One prefill-only generation against the full "
        "generation above (CUDA activity only): the difference, per decode step. gemm is the weight matmuls, "
        "attention the SDPA/flash kernels.</p>"
        + phase("Prefill", kernels["prefill"])
        + phase("Decode step (per token)", kernels["decode_step"])
    )


# Profiles of whole programs (tperf.serve.report, tperf.processors.report): no phases, no single model's tensors
WHOLE_PROGRAM = ("serve", "processors")
# The files of a memory recording, raw or summarized (tperf.memory.record, build)
RECORDINGS = ("gpu_summary.json", "gpu_snapshot.pickle", "host.memray.bin", "host_summary.json")


def subject_of(profile: dict) -> str:
    if profile.get("kind") == "processors":
        return "multimodal processors"
    return str(profile.get("model_id", "?"))


def title_of(profile: dict) -> str:
    return f"Memory profile: {subject_of(profile)}"


def time_title_of(profile: dict) -> str:
    return f"Time profile: {subject_of(profile)}"


def has_memory(profile: dict, gpu: dict | None, host: dict | None) -> bool:
    """Whether a profile has a memory report: a whole-program profile has one only with a GPU or host recording."""
    return profile.get("kind") not in WHOLE_PROGRAM or gpu is not None or host is not None


def meta_line(profile: dict) -> str:
    """The scenario and the versions it ran on, under a report's title."""
    if profile.get("kind") == "serve":  # tperf.serve.report
        sv = profile.get("serve") or {}
        scenario = (f"transformers serve · {sv.get('scenario')} · {sv.get('conversations')} conversation(s) × "
                    f"{sv.get('turns')} turns · replies of {sv.get('max_tokens')} tokens · concurrency "
                    f"{sv.get('concurrency')} · server args: {sv.get('server_args') or 'none'}")  # fmt: skip
        return (f"<p class='meta'>{esc(scenario)}<br>transformers "
                f"<code>{esc(str(profile.get('commit_id', '?'))[:12])}</code></p>")  # fmt: skip
    if profile.get("kind") == "processors":  # tperf.processors.report
        n = len(profile.get("scenarios") or [])
        return (f"<p class='meta'>tperf.processors.bench · {n} scenario(s), every stage<br>transformers "
                f"<code>{esc(str(profile.get('commit_id', '?'))[:12])}</code></p>")  # fmt: skip
    cfg = profile.get("config") or {}
    v = profile.get("versions") or {}
    scenario = (f"batch {cfg.get('batch_size')} · prompt {cfg.get('sequence_length')} tokens · "
                f"{cfg.get('num_tokens_to_generate')} new tokens · {cfg.get('attn_implementation')}"
                + (f" · compile {cfg['compile_kwargs'].get('mode')}" if cfg.get("compile_kwargs") else "")
                + (" · continuous batching" if cfg.get("continuous_batching") else ""))  # fmt: skip
    return (
        f"<p class='meta'>{esc(scenario)}<br>transformers <code>{esc(str(profile.get('commit_id', '?'))[:12])}</code>"
        f" ({esc(v.get('transformers'))}) · torch {esc(v.get('torch'))} · CUDA {esc(v.get('cuda'))} · "
        f"{esc(profile.get('gpu_name') or 'no GPU')}</p>"
    )


def render_body(profile: dict, gpu: dict | None, host: dict | None, links: dict, python: dict | None = None) -> str:
    """The report's content, inside <div class="mem">: every value from the data is escaped, and there is no script.

    links: "flamegraph" and "memory_viz" (URLs, or absent), "time" (the time report, which then holds the python
    pass instead of this page), "files" ([(name, what)] listed at the end)."""
    links = {**links, "code": code_refs(profile)}
    marks = profile.get("marks") or []
    weights = profile.get("weights") or {}
    load = profile.get("load_memory") or {}
    names = [m["name"] for m in marks]
    title = title_of(profile)
    parts = [f"<div class='mem'><h1>{esc(title)}</h1>", meta_line(profile)]
    if links.get("time"):
        parts.append(f"<p>Where the time went: <a href='{esc(links['time'])}'>time report</a> (py-spy).</p>")
        python = None
    whole = profile.get("kind") in WHOLE_PROGRAM
    if not has_memory(profile, gpu, host):
        parts.append("<p class='muted'>This run has no memory pass: only its time is profiled.</p></div>")
        return "".join(parts)
    if profile.get("error"):
        parts.append(f"<div class='error'>The scenario failed: <code>{esc(profile['error'])}</code>. "
                     "Everything below was recorded up to the failure.</div>")  # fmt: skip

    last = marks[-1] if marks else {}
    if whole:
        reserved_peak = max(gpu["reserved"]) if gpu and gpu.get("reserved") else None
        tiles = [
            tile("GPU peak allocated", fmt_bytes(gpu["peak_bytes"]) if gpu else "–", "the whole process"),
            tile("GPU peak reserved", fmt_bytes(reserved_peak) if reserved_peak is not None else "–",
                 "the caching allocator's high-water mark"),
            tile("Host peak", fmt_bytes(host["peak_bytes"]) if host else "–", "memray's high-water mark"),
        ]  # fmt: skip
    tiles = tiles if whole else [
        tile("Model tensors", fmt_mb(weights.get("weights_mb")), load.get("weights_dtypes", "")),
        tile("GPU peak allocated", fmt_bytes(gpu["peak_bytes"]) if gpu else "–",
             f"{fmt_mb((gpu['peak_bytes'] / MB) - weights.get('weights_mb', 0))} above the model" if gpu else ""),
        tile("GPU peak reserved", fmt_mb((last.get("device") or {}).get("peak_reserved_mb")),
             "the caching allocator's high-water mark"),
        tile("GPU, whole process", fmt_mb(last.get("process_gpu_mb")), "NVML, at the end (cache emptied)"),
        tile("Host peak RSS", fmt_mb((last.get("host") or {}).get("rss_peak_mb")), "whole run (VmHWM)"),
        tile("Read during load", fmt_mb(load.get("load_file_read_mb")),
             f"{fmt_mb(load.get('load_disk_read_mb'))} from disk"),
    ]  # fmt: skip
    if not whole:  # the checks read phase counters and the model's tensors
        parts.append(findings_box(profile, gpu, host, python))
    parts.append(f"<div class='tiles'>{''.join(tiles)}</div>")

    explore = []
    if links.get("memory_viz"):
        explore.append(
            f"<a href='{esc(links['memory_viz'])}' target='_blank' rel='noopener'>Every GPU allocation ↗"
            "<small>PyTorch's memory viewer, this run's allocator trace loaded</small></a>"
        )
    if links.get("flamegraph"):
        explore.append(
            f"<a href='{esc(links['flamegraph'])}' target='_blank' rel='noopener'>Host memory flamegraph ↗"
            "<small>memray, at the host peak</small></a>"
        )
    if explore:
        parts.append(f"<div class='explore'>{''.join(explore)}</div>")

    if not whole:
        parts.append("<h2>Phases</h2>" + phase_table(marks))

    # GPU
    parts.append("<h2>GPU memory</h2>")
    if gpu is None:
        parts.append("<p class='muted'>No GPU trace (no CUDA device, or gpu_snapshot.pickle missing).</p>")
    else:
        phase_marks = [(x, names[i] if 0 <= i < len(names) else f"#{i}") for i, x in gpu["phases"]]
        x_label = "seconds" if gpu["time_axis"] else "allocator events"
        layers = [(c, gpu["by_category"][c], COLORS[c]) for c in CATEGORIES if any(gpu["by_category"][c])]
        lines = [("reserved by the caching allocator", gpu["reserved"], "var(--muted)")]
        parts.append(
            "<div class='card'>"
            + legend([(n, c, "") for n, _, c in layers] + [("reserved (cached)", "var(--muted)", "dash")])
            + area_chart(gpu["x"], layers, lines, phase_marks, x_label, (gpu["peak_x"], gpu["peak_bytes"]))
            + (
                "<div class='error'>The trace's ring buffer wrapped: the earliest events are missing, so totals "
                "and categories undercount what was allocated before. Rerun with a larger <code>--max-entries</code>."
                "</div>"
                if gpu["truncated"]
                else ""
            )
            + f"<p class='note'>{gpu['events']:,} allocator events; each point is the highest total of its interval. "
            "Category comes from the allocating stack and phase: allocated while loading → weights &amp; buffers, "
            "<code>cache_utils.py</code> → KV cache, inductor / dynamo / CUDA graph code → compile, everything else → "
            "activations &amp; temporaries. Memory a CUDA graph replay uses lives in its private pool, allocated once "
            "at capture.</p></div>"
        )
        above = [(c, v, col) for c, v, col in layers if c not in ("weights & buffers", "before recording")]
        if above:
            parts.append(
                "<h3>Above the model: what generation adds</h3><div class='card'>"
                + legend([(n, c, "") for n, _, c in above])
                + area_chart(gpu["x"], above, [], phase_marks, x_label)
                + "<p class='note'>The same timeline without the model's weights and buffers, so the KV cache and "
                "activations are visible at their own scale.</p></div>"
            )
        parts.append("<h3>At the peak, by category</h3><div class='card'>"
                     + bars(gpu["peak_by_category"], gpu["peak_bytes"], COLORS) + "</div>")  # fmt: skip
        parts.append("<h3>At the peak, by the code that allocated it</h3>"
                     + sites_table(gpu["peak_sites"], gpu["peak_bytes"], refs=links["code"]))  # fmt: skip

    # Model tensors
    if not whole:
        parts.append("<h2>Model tensors</h2>")
        if weights:
            total = weights.get("weights_mb") or 0
            parts.append(
                "<div class='cols'><div class='card'><h3 style='margin-top:0'>By dtype</h3>"
                + bars({k: v for k, v in (weights.get("by_dtype_mb") or {}).items()}, total, unit_bytes=False)
                + "<h3>By device</h3>" + bars(weights.get("by_device_mb") or {}, total, unit_bytes=False)
                + f"<p class='note'>Parameters {esc(fmt_mb(weights.get('parameters_mb')))}, buffers "
                f"{esc(fmt_mb(weights.get('buffers_mb')))}; tied tensors counted once.</p></div>"
                "<div class='card'><h3 style='margin-top:0'>Largest modules (layers merged)</h3>"
                + bars(weights.get("top_modules_mb") or {}, total, unit_bytes=False) + "</div></div>"
            )  # fmt: skip
        else:
            parts.append("<p class='muted'>The model was not loaded.</p>")

    # Host
    parts.append("<h2>Host memory</h2>")
    if host is None:
        parts.append("<p class='muted'>No memray trace (run without <code>--no-memray</code>, with memray installed)."
                     "</p>")  # fmt: skip
    else:
        host_marks = [((m["time_ms"] - host["start_ms"]) / 1e3, m["name"]) for m in marks]
        parts.append(
            "<div class='card'>"
            + legend([("resident (RSS)", "var(--c1)", ""), ("heap tracked by memray", "var(--c2)", "dash")])
            + area_chart(host["x"], [("RSS", host["rss"], "var(--c1)")], [("heap", host["heap"], "var(--c2)")],
                         host_marks, "seconds")
            + "<p class='note'>RSS includes file pages mapped from safetensors files; memray's heap counts what was "
            "allocated, including whole mmap'd files, whether their pages were read or not.</p></div>"
        )  # fmt: skip
        flame = links.get("flamegraph")
        parts.append(
            "<h3>At the peak</h3><div class='cols'><div class='card'>"
            + tile("memray peak", fmt_bytes(host["peak_bytes"]), f"{host['total_allocations']:,} allocations")
            + "<h3>By phase</h3>" + bars(host["by_phase"], host["peak_bytes"])
            + "</div><div class='card'><h3 style='margin-top:0'>By allocator</h3>"
            + bars(host["by_allocator"], host["peak_bytes"])
            + "<p class='note'><code>mmap</code> is mostly mapped files (safetensors): address space, resident only "
            "where read.</p></div></div>"
            + (f"<p>Full flamegraph: <a href='{esc(flame)}' target='_blank' rel='noopener'>memray flamegraph</a>"
               f"{' (native frames included)' if host['native'] else ''}.</p>" if flame else "")
            + "<h3>Heap at the peak (malloc and friends), by the code that allocated it</h3>"
            + sites_table(host["heap_sites"], host["peak_bytes"], show_allocators=True, refs=links["code"])
            + "<h3>Mapped at the peak (mmap: files, CUDA driver mappings)</h3>"
            + sites_table(host["mmap_sites"], host["peak_bytes"], show_allocators=True, refs=links["code"])
        )  # fmt: skip

    if not links.get("time"):
        parts.append(time_actions(links))
        parts.append(python_section(python, links))

    if links.get("files"):
        parts.append(
            "<h2>Files</h2><ul>"
            + "".join(f"<li><code>{esc(name)}</code>: {esc(what)}</li>" for name, what in links["files"])
            + "</ul><p class='note'>To browse every GPU allocation, gunzip <code>gpu_snapshot.pickle.gz</code> and "
            "open it in <a href='https://pytorch.org/memory_viz'>pytorch.org/memory_viz</a> (it stays in the "
            "browser).</p>"
        )
    parts.append("</div>")
    return "".join(parts)


def render(profile: dict, gpu: dict | None, host: dict | None, links: dict, python: dict | None = None) -> str:
    """A standalone page."""
    return (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>{esc(title_of(profile))}</title>"
        f"<style>{TOKENS}{RULES}{TIME_RULES}</style></head><body>{render_body(profile, gpu, host, links, python)}</body></html>"
    )


def render_time_body(
    profile: dict, python: dict | None, links: dict, gpu_versions: list[tuple[dict, dict]] | None = None
) -> str:
    """The time report: the python pass of the profile run, with the same guarantees as render_body (no script, every
    value escaped). links: "memory" (the memory report), "python_stacks" (the folded stacks). gpu_versions: extra GPU
    captures of the same scenario, (profile, links) each, shown as versions of the GPU activity panel."""
    links = {**links, "code": code_refs(profile)}
    parts = [
        f"<div class='mem time-report'><h1>{esc(time_title_of(profile))}</h1>",
        meta_line(profile),
        time_actions(links),
    ]
    from tperf.memory.device import device_findings

    found, passed = time_findings(python, profile.get("device"))
    device_found, device_passed = device_findings(profile.get("device"))
    found, passed = found + device_found, passed + device_passed
    if found or passed:
        parts.append(checks_box(found, passed))
    gpu_panel = gpu_activity(profile, links, gpu_versions or [])
    if python and gpu_panel:
        parts.append(
            pass_tabs(
                [
                    ("gpu-activity", "GPU activity", gpu_panel),
                    ("host-time", "Sampled host time", python_section(python, links, heading=False)),
                ]
            )
        )
    else:
        parts.append(python_section(python, links) if python or not gpu_panel else "")
        parts.append(gpu_panel)
    parts.append("</div>")
    return "".join(parts)


def capture_label(profile: dict) -> str:
    """A GPU capture's configuration, e.g. "sdpa · compiled"."""
    config = profile.get("config") or {}
    mode = "compiled" if config.get("compile_kwargs") is not None else "eager"
    return f"{config.get('attn_implementation') or '?'} · {mode}"


def gpu_activity(profile: dict, links: dict, versions: list[tuple[dict, dict]]) -> str:
    """The GPU activity panel: the profile's own device pass, and each extra GPU capture of the same scenario (another
    configuration, e.g. compiled, which records the Kernel Hub callers), newest kind first, one shown at a time."""
    panels = [
        (esc(capture_label(p)), panel)
        for p, extra in versions
        if (panel := device_section(p.get("device"), {**extra, "code": links.get("code")}))
    ]
    own = device_section(profile.get("device"), links)
    if own:
        panels.append((esc(capture_label(profile)) + " (this profile)", own))
    if len(panels) < 2:
        return panels[0][1] if panels else ""
    return time_choices("gpu-capture", "Capture", panels)


def pass_tabs(tabs: list[tuple[str, str, str]]) -> str:
    """Tabs with their own address (#id), no script: the targeted panel shows, else the first (time_report.css, which
    names the ids). Callers escape labels and panels."""
    nav = "".join(
        f"<a href='#{i}' class='{'default' if n == 0 else ''}'>{label}</a>" for n, (i, label, _) in enumerate(tabs)
    )
    panels = "".join(
        f"<section id='{i}' class='pass-panel{' default' if n == 0 else ''}'>{panel}</section>"
        for n, (i, _, panel) in enumerate(tabs)
    )
    return f"<div class='passes'><nav class='pass-tabs' aria-label='Profiling pass'>{nav}</nav>{panels}</div>"


def render_time(profile: dict, python: dict | None, links: dict) -> str:
    """The time report as a standalone page."""
    return (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>{esc(time_title_of(profile))}</title>"
        f"<style>{TOKENS}{RULES}{TIME_RULES}</style></head><body>{render_time_body(profile, python, links)}"
        f"<script>{TIMELINE_RESIZE_JS}\n{LOCAL_FIREFOX_JS}</script></body></html>"
    )


def render_time_fragment(
    profile: dict, python: dict | None, links: dict, gpu_versions: list[tuple[dict, dict]] | None = None
) -> dict:
    """The time report for a host page, like render_fragment: {title, css, body}."""
    return {
        "title": time_title_of(profile),
        "css": SITE_TOKENS + RULES + TIME_RULES,
        "body": render_time_body(profile, python, links, gpu_versions),
    }


def render_fragment(
    profile: dict, gpu: dict | None, host: dict | None, links: dict, python: dict | None = None
) -> dict:
    """For a host page with its own header and styles (the Transformers CI dashboard): {title, css, body}. The body
    has no script and escapes every value, so the host page can inline it."""
    return {
        "title": title_of(profile),
        "css": SITE_TOKENS + RULES + TIME_RULES,
        "body": render_body(profile, gpu, host, links, python),
    }


def load_summaries(profile_dir: Path) -> tuple[dict, dict | None, dict | None]:
    """profile.json, gpu_summary.json and host_summary.json of a profile directory (the last two may be absent)."""

    def read(name: str):
        path = Path(profile_dir) / name
        return json.loads(path.read_text()) if path.exists() else None

    return read("profile.json"), read("gpu_summary.json"), read("host_summary.json")


def load_python_summary(profile_dir: Path) -> dict | None:
    """python_summary.json of a profile directory (absent before the python pass existed, or without py-spy)."""
    path = Path(profile_dir) / "python_summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def time_report_page(profile_dir: Path, profile: dict, python: dict | None, public_files: dict | None = None) -> str:
    # A whole-program profile (serve, processors) has a memory report only with a GPU or host recording
    recorded = any((profile_dir / n).is_file() for n in RECORDINGS)
    links = {"memory": "report.html"} if profile.get("kind") not in WHOLE_PROGRAM or recorded else {}
    if (profile_dir / "python.folded").is_file():
        links["python_stacks"] = "python.folded"
    if (profile_dir / firefox_profile.FILENAME).is_file():
        links["firefox_profile"] = firefox_profile.FILENAME
    if (profile_dir / kernel_timeline.FILENAME).is_file():
        links["kernel_timeline"] = kernel_timeline.FILENAME
    for name in ("device_trace", "device_trace_host"):
        filename = f"{name}.json.gz"
        if (profile_dir / filename).is_file():
            links[name] = filename
    return render_time(profile, python, {**links, **(public_files or {})})


def build(profile_dir: Path) -> Path:
    """report.html from a profile directory; also writes host_summary.json (from host.memray.bin), so the report can
    be rendered again without memray (tperf.memory.report.render_fragment, from the published summaries)."""
    profile_dir = Path(profile_dir)
    profile = json.loads((profile_dir / "profile.json").read_text())
    files = [("profile.json", "phase counters and the model's tensors")]
    links: dict = {"files": files}
    gpu = None
    snap_path = profile_dir / "gpu_snapshot.pickle"
    summary_path = profile_dir / "gpu_summary.json"
    if summary_path.exists():
        gpu = json.loads(summary_path.read_text())
        files.append(("gpu_summary.json", "the GPU trace, replayed: timeline and live set at the peak"))
    elif snap_path.exists():
        with open(snap_path, "rb") as f:
            snapshot = pickle.load(f)
        gpu = analyze_gpu(snapshot, profile.get("marker_function", "_tperf_phase_marker"),
                          profile.get("marker_unit", 1 << 20))  # fmt: skip
    if (profile_dir / "gpu_snapshot.pickle.gz").exists():
        files.append(("gpu_snapshot.pickle.gz", "the CUDA allocator's history, for pytorch.org/memory_viz"))
    host = None
    host_bin = profile_dir / "host.memray.bin"
    host_summary = profile_dir / "host_summary.json"
    if host_bin.exists():
        try:
            host = analyze_host(host_bin)
            host_summary.write_text(json.dumps(host, separators=(",", ":")))
            files.append(("host.memray.bin", "memray capture (memray flamegraph / summary / tree)"))
            flame = profile_dir / "host-flamegraph.html"
            if memray_flamegraph(host_bin, flame):
                links["flamegraph"] = flame.name
                files.append((flame.name, "memray flamegraph of the host memory at its peak"))
        except ImportError:
            print("memray is not installed: host section from host_summary.json, if any", file=sys.stderr)
    if host is None and host_summary.exists():
        host = json.loads(host_summary.read_text())
    python = load_python_summary(profile_dir)
    if python is not None:
        files.append(("python_summary.json", "the python pass: time by phase, area of code and function"))
    if (profile_dir / "python.folded").exists():
        links["python_stacks"] = "python.folded"
        if python and python.get("rate"):
            firefox_profile.write_profile(
                profile_dir / "python.folded", profile_dir / firefox_profile.FILENAME, python["rate"]
            )
        files.append(("python.folded", "py-spy's original folded stacks"))
    if python is not None or profile.get("device"):
        trace = profile_dir / kernel_timeline.DATA_FILENAME
        if not trace.is_file():
            trace = profile_dir / "device_trace.json.gz"
        if trace.is_file():
            kernel_timeline.write_timeline(trace, profile_dir / kernel_timeline.FILENAME)
        for name in ("device_trace.json.gz", "device_trace_host.json.gz"):
            if (profile_dir / name).exists():
                files.append((name, "the device pass's profiler trace (ui.perfetto.dev)"))
        (profile_dir / "time.html").write_text(time_report_page(profile_dir, profile, python), encoding="utf-8")
        links["time"] = "time.html"
        files.append(("time.html", "the time report: the python pass"))
    out = profile_dir / "report.html"
    out.write_text(render(profile, gpu, host, links, python))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("profile_dir", type=Path)
    a = p.parse_args(argv)
    print(build(a.profile_dir))


if __name__ == "__main__":
    main()
