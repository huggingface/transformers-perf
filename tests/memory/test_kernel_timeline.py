import gzip
import json

from tperf.memory.kernel_timeline import timeline_data, write_timeline


def test_overlapping_streams_keep_timestamps_durations_and_names(tmp_path):
    name = "gemm</script>"
    kernels = [
        {"ph": "X", "cat": "kernel", "ts": 101.5, "dur": 3.25, "args": {"device": 1, "stream": 2}, "name": name},
        {"ph": "X", "cat": "kernel", "ts": 100, "dur": 4, "pid": 0, "tid": 7, "name": name},
        {"ph": "X", "cat": "cpu_op", "ts": 0, "dur": 100, "name": "aten::mm"},
    ]
    assert timeline_data(kernels) == {
        "names": [[name, "gemm"]],
        "lanes": [
            {"kind": "kernel", "name": "GPU 0 · stream 7", "events": [[0, 4, 0]]},
            {"kind": "kernel", "name": "GPU 1 · stream 2", "events": [[1.5, 3.25, 0]]},
        ],
    }
    trace, out = tmp_path / "device_trace.json.gz", tmp_path / "kernel-timeline.html"
    with gzip.open(trace, "wt") as stream:
        json.dump({"traceEvents": kernels}, stream)
    write_timeline(trace, out)
    assert name not in out.read_text() and r"gemm\u003c/script>" in out.read_text()


def test_host_sync_and_copy_lanes_use_capture_clock():
    def event(cat, name, ts, dur, thread):
        return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": thread}

    data = timeline_data(
        [
            event("cuda_runtime", "cudaMemcpyAsync", 10, 4, 27),
            event("gpu_memcpy", "Memcpy HtoD", 12, 1, 7),
            event("kernel", "gemm", 15, 5, 7),
            event("cuda_driver", "cuStreamSynchronize", 17, 7, 27),
            event("cuda_runtime", "cudaStreamWaitEvent", 25, 1, 27),
        ]
    )
    assert data["names"] == [
        ["cudaMemcpyAsync", "CPU copy call"],
        ["Memcpy HtoD", "GPU transfer"],
        ["gemm", "gemm"],
        ["cuStreamSynchronize", "Host sync"],
    ]
    assert [(lane["kind"], lane["events"]) for lane in data["lanes"]] == [
        ("kernel", [[5, 5, 2]]),
        ("host", [[0, 4, 0], [7, 7, 3]]),
        ("transfer", [[2, 1, 1]]),
    ]
