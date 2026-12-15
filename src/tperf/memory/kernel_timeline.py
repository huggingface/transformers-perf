"""Portable, interactive CUDA stream timeline from a torch.profiler Chrome trace."""

import gzip
import json
import re
from pathlib import Path

from tperf.memory.device import kernel_category, read_capture

FILENAME = "kernel-timeline.html"
DATA_FILENAME = "kernel-activity.json.gz"


# Stream waits enqueue a dependency on the GPU. Only these calls explicitly synchronize the host.
HOST_SYNCS = {
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cuCtxSynchronize",
    "cuStreamSynchronize",
    "cuEventSynchronize",
}


def kernel_identity(symbol: str) -> tuple[str, str | None]:
    """A display family and, for distinctive implementations, a possible Kernel Hub repo.

    The CUDA profiler records entry points. Other distributions can build the same sources.
    Match implementation signatures, never assign a repo from the operation category.
    """
    name = symbol.removeprefix("void ")
    if re.match(r"(?:flash::)?flash_fwd(?:_splitkv(?:_combine)?)?_kernel<Flash_fwd_kernel_traits<", name):
        return "FlashAttention 2 forward", "kernels-community/flash-attn2"
    if name.startswith("vllm::act_and_mul_kernel<"):
        return "vLLM gated activation", "kernels-community/activation"
    if name.startswith("selective_scan_fwd_kernel<Selective_Scan_fwd_kernel_traits<"):
        return "Mamba selective scan", "kernels-community/mamba-ssm"
    if name.startswith("pytorch_flash::flash_fwd"):
        return "PyTorch FlashAttention forward", None
    if name.startswith("fmha_cutlass") and "PyTorchMemEffAttention::" in name:
        return "PyTorch memory-efficient attention", None
    if "cublasGemvParams" in name:
        return "cuBLAS matrix-vector multiply", None
    if "gemm" in name.lower():
        if name.startswith("cutlass::"):
            return "CUTLASS matrix multiply", None
        if name.startswith(("ampere_", "volta_", "sm80_", "sm90_")):
            return "CUDA matrix multiply", None
    fused = re.fullmatch(r"triton_(?:poi|per|red|for)_fused_(.+)_\d+", name)
    if fused:
        return "Triton fused · " + re.sub(r"_+", " ", fused[1].strip("_")), None
    if name.startswith("at::native::"):
        for marker, label in (
            ("::FillFunctor<", "fill"),
            ("::MulFunctor<", "multiply"),
            ("::CUDAFunctor_add<", "add"),
            ("::converting_copy_kernel_cuda<", "copy and cast"),
            ("::MeanOps<", "mean reduction"),
            ("::ArgMaxOps<", "argmax reduction"),
        ):
            if marker in name:
                return "PyTorch · " + label, None
        operation = re.search(r"at::native::(\w+)_kernel_cuda\(", name)
        if operation:
            return "PyTorch · " + operation[1].replace("_", " "), None
    return symbol, None


def kernel_usage(names, lanes):
    """Group launches across GPU streams. Durations add even when streams overlap."""
    groups = {}
    by_name = {}
    for (kind, _), events in lanes.items():
        if kind != "kernel":
            continue
        for _, duration, index in events:
            if index not in by_name:
                label, hub = kernel_identity(names[index][0])
                caller = names[index][2:4]
                key = (label, hub, *caller)
                if key not in groups:
                    groups[key] = {"label": label, "hub": hub, "names": [], "launches": 0, "total_us": 0}
                    if caller:
                        groups[key].update(caller=caller[0], revision=caller[1])
                group = groups[key]
                group["names"].append(index)
                by_name[index] = group
            group = by_name[index]
            group["launches"] += 1
            group["total_us"] += duration
    return list(groups.values())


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
    categories = {"kernel", "gpu_memcpy", "cuda_runtime", "cuda_driver"}
    timed = (e for e in events if e.get("cat") in categories and e.get("ph") == "X" and e.get("dur", 0) > 0)
    for event in sorted(timed, key=lambda e: e["ts"]):
        entry = event_lane(event)
        if entry is None:
            continue
        lane, category = entry
        if origin is None:
            origin = event["ts"]
        key = (event["name"], category)
        args = event.get("args") or {}
        if lane[0] == "kernel" and args.get("Hub caller"):
            key += (args["Hub caller"], args.get("Hub revision"), args.get("Hub evidence"))
        name = names.setdefault(key, len(names))
        lanes.setdefault(lane, []).append([round(event["ts"] - origin, 3), event["dur"], name])
    symbols = [list(key) for key in names]
    return {
        "names": symbols,
        "kernels": kernel_usage(symbols, lanes),
        "lanes": [
            {"kind": kind, "name": label, "events": rows}
            for (kind, label), rows in sorted(
                lanes.items(), key=lambda item: ("kernel", "host", "transfer").index(item[0][0])
            )
        ],
    }


def write_activity(capture: dict, directory: Path) -> None:
    """The dashboard needs the timeline lanes and callers, a small fraction of the full host trace."""
    data = timeline_data(capture["traceEvents"])
    data["provenance"] = capture["kernelProvenance"]
    with gzip.open(directory / DATA_FILENAME, "wt", compresslevel=6) as out:
        json.dump(data, out, separators=(",", ":"), allow_nan=False)


def write_timeline(trace: Path, destination: Path) -> None:
    capture = read_capture(trace)
    if trace.name == DATA_FILENAME:
        data = capture
    else:
        data = timeline_data(capture.get("traceEvents", []))
        if "kernelProvenance" in capture:
            data["provenance"] = capture["kernelProvenance"]
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("kernel_timeline.html").read_text(encoding="utf-8")
    destination.write_text(html.replace("__TRACE_DATA__", payload), encoding="utf-8")
