"""Portable, interactive CUDA stream timeline from a torch.profiler Chrome trace."""

import json
from pathlib import Path

from tperf.memory.device import kernel_category, read_trace

FILENAME = "kernel-timeline.html"


def timeline_data(events: list[dict]) -> dict:
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel" and e.get("dur", 0) > 0),
        key=lambda e: e["ts"],
    )
    names: dict[str, int] = {}
    lanes: dict[tuple, list] = {}
    origin = kernels[0]["ts"] if kernels else 0
    for event in kernels:
        args = event.get("args") or {}
        lane = (args.get("device", event.get("pid", "?")), args.get("stream", event.get("tid", "?")))
        name = names.setdefault(event["name"], len(names))
        lanes.setdefault(lane, []).append([round(event["ts"] - origin, 3), event["dur"], name])
    return {
        "names": [[n, kernel_category(n)] for n in names],
        "lanes": [{"name": f"GPU {dev} · stream {stream}", "events": rows} for (dev, stream), rows in lanes.items()],
    }


def write_timeline(trace: Path, destination: Path) -> None:
    data = timeline_data(read_trace(trace))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("kernel_timeline.html").read_text(encoding="utf-8")
    destination.write_text(html.replace("__TRACE_DATA__", payload), encoding="utf-8")
