"""Portable, interactive CUDA stream timeline from a torch.profiler Chrome trace."""

import json
from pathlib import Path

from tperf.memory.device import kernel_category, read_trace

FILENAME = "kernel-timeline.html"


# Stream waits enqueue a dependency on the GPU. Only these calls explicitly synchronize the host.
HOST_SYNCS = {
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cuCtxSynchronize",
    "cuStreamSynchronize",
    "cuEventSynchronize",
}


def event_lane(event: dict):
    name, cat = event["name"], event.get("cat")
    args = event.get("args") or {}
    if cat in ("kernel", "gpu_memcpy"):
        device = args.get("device", event.get("pid", "?"))
        stream = args.get("stream", event.get("tid", "?"))
        if cat == "kernel":
            return ("kernel", f"GPU {device} · stream {stream}"), kernel_category(name)
        return ("transfer", f"GPU {device} · stream {stream}"), "GPU transfer"
    if cat in ("cuda_runtime", "cuda_driver"):
        if name.split("_")[0] in HOST_SYNCS:
            category = "Host sync"
        elif name.startswith(("cudaMemcpy", "cuMemcpy")):
            category = "CPU copy call"
        else:
            return None
        return ("host", f"CPU {event.get('pid', '?')} · thread {event.get('tid', '?')}"), category
    return None


def timeline_data(events: list[dict]) -> dict:
    names: dict[tuple, int] = {}
    lanes: dict[tuple, list] = {}
    origin = None
    for event in sorted((e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0), key=lambda e: e["ts"]):
        entry = event_lane(event)
        if entry is None:
            continue
        lane, category = entry
        if origin is None:
            origin = event["ts"]
        name = names.setdefault((event["name"], category), len(names))
        lanes.setdefault(lane, []).append([round(event["ts"] - origin, 3), event["dur"], name])
    return {
        "names": [list(key) for key in names],
        "lanes": [
            {"kind": kind, "name": label, "events": rows}
            for (kind, label), rows in sorted(
                lanes.items(), key=lambda item: ("kernel", "host", "transfer").index(item[0][0])
            )
        ],
    }


def write_timeline(trace: Path, destination: Path) -> None:
    data = timeline_data(read_trace(trace))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("kernel_timeline.html").read_text(encoding="utf-8")
    destination.write_text(html.replace("__TRACE_DATA__", payload), encoding="utf-8")
