from tperf.memory.kernel_provenance import annotate
from tperf.memory.kernel_timeline import timeline_data


def test_observed_caller_is_per_launch_and_requires_same_capture_evidence():
    inventory = [{"module": "mod", "directory": "/snap/kernel", "repo_id": "org/repo", "revision": "abc"}]

    def event(cat, name, ts, dur, args, tid=1):
        return dict(ph="X", cat=cat, name=name, ts=ts, dur=dur, args=args, pid=1, tid=tid)

    def launch(correlation, ts, **args):
        return event("cuda_runtime", "cudaLaunchKernel", ts, 1, {"correlation": correlation, **args})

    def kernel(correlation, node=0):
        return event("kernel", "same GEMV", 100, 4, {"correlation": correlation, "graph node id": node})

    kernels = [kernel(1), kernel(2), kernel(3), kernel(4, 501), kernel(4, 502), kernel(5)]
    events = [
        event("python_function", "/snap/kernel/run.py(1): gemv", 0, 10, {}),
        event("python_function", "/snap/kernel_2/run.py(1): other", 10, 10, {}),
        launch(1, 2),
        launch(2, 15),
        event("cpu_op", "mod::mm", 20, 3, {"External id": 7}),
        launch(3, 21, **{"External id": 7}),
        event("cuda_runtime", "cudaGraphLaunch", 2, 1, {"correlation": 4}),
        event("cuda_runtime", "cudaLaunchKernel", 2, 1, {"correlation": 5}, tid=2),
        *kernels,
    ]
    stats = annotate(events, inventory, {501: {"Hub caller": "org/repo", "Hub revision": "abc"}})
    assert stats == {"launches": 6, "graph_launches": 2, "attributed_launches": 3}
    assert [k["args"].get("Hub evidence") for k in kernels] == [
        "Python frame",
        None,
        "custom operator",
        "graph capture",
        None,
        None,
    ]
    families = timeline_data(events)["kernels"]
    assert {(f.get("caller"), f.get("revision"), f["launches"], f["total_us"]) for f in families} == {
        ("org/repo", "abc", 3, 12),
        (None, None, 3, 12),
    }
