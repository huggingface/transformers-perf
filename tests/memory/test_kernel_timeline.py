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
            {"name": "GPU 0 · stream 7", "events": [[0, 4, 0]]},
            {"name": "GPU 1 · stream 2", "events": [[1.5, 3.25, 0]]},
        ],
    }
    trace, out = tmp_path / "device_trace.json.gz", tmp_path / "kernel-timeline.html"
    with gzip.open(trace, "wt") as stream:
        json.dump({"traceEvents": kernels}, stream)
    write_timeline(trace, out)
    assert name not in out.read_text() and r"gemm\u003c/script>" in out.read_text()
