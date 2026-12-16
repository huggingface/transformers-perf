import json

from tperf.memory.device import (
    device_findings,
    gap_attribution,
    gpu_idle,
    python_label,
    self_intervals,
    summarize_syncs,
)
from tperf.memory.report import build

TF = "/opt/bench/x/src/transformers"
STOP = (f"{TF}/generation/utils.py", 395, "__call__")
SAMPLE = (f"{TF}/generation/utils.py", 3290, "_sample")
TORCH = ("/venv/lib/python3.14/site-packages/torch/_tensor.py", 1200, "cpu")
HARNESS = ("/opt/bench/x/src/tperf/harness/framework/benchmark_runner.py", 468, "time_generate")


def kernel(ts, dur):
    return {"ph": "X", "cat": "kernel", "name": "k", "ts": ts, "dur": dur}


def py(name, ts, dur, tid=1):
    return {"ph": "X", "cat": "python_function", "name": name, "ts": ts, "dur": dur, "tid": tid}


def test_syncs_are_grouped_by_the_first_frame_outside_torch():
    calls = [[HARNESS, SAMPLE, STOP, TORCH]] * 128 + [[HARNESS, TORCH]]
    s = summarize_syncs(calls, tokens=128, generations=1)
    assert s["total"] == 129 and s["workload"] == 128 and s["per_token"] == 1.0
    top = s["sites"][0]
    assert top["site"] == "transformers/generation/utils.py:395 __call__"
    assert top["area"] == "transformers generation"
    assert top["stack"][1] == "transformers/generation/utils.py:3290 _sample"
    assert s["sites"][1]["area"] == "benchmark tool"


def test_gpu_idle_measures_the_gaps_between_device_activity():
    # two steps: 6 µs + 4 µs of kernels, a 2 µs launch gap, then a 1500 µs stall
    events = [kernel(0, 6), kernel(8, 4), kernel(1512, 6), {"ph": "X", "cat": "cpu_op", "ts": 0, "dur": 9999}]
    idle = gpu_idle(events, tokens=2)
    assert idle["window_ms"] == 1.518 and idle["busy_ms"] == 0.016
    assert abs(idle["idle_share"] - 1502 / 1518) < 1e-9
    assert idle["gaps"] == 2
    assert idle["idle_by_gap_ms"]["< 10 µs"] == 0.002 and idle["idle_by_gap_ms"]["≥ 1 ms"] == 1.5


def test_overlapping_kernels_count_once():
    assert gpu_idle([kernel(0, 10), kernel(5, 10)], tokens=1)["idle_ms"] == 0


def test_self_intervals_remove_children():
    pieces = self_intervals([py("outer", 0, 100), py("a", 10, 20), py("b", 50, 10), py("c", 52, 2)])
    own = {}
    for name, s, e in pieces:
        own[name] = own.get(name, 0) + e - s
    assert own == {"outer": 70, "a": 20, "b": 8, "c": 2}


def test_gap_attribution_charges_python_own_time_inside_gaps():
    events = [
        kernel(0, 100),
        kernel(400, 100),  # gap 100..400
        py(f"{TF}/generation/utils.py(3200): _sample", 0, 500),
        py(f"{TF}/generation/utils.py(722): prepare_inputs_for_generation", 150, 100),
        py("<built-in method item of Tensor object>", 20, 70),  # inside a busy stretch: not in a gap
        py("other thread", 100, 300, tid=2),
    ]
    a = gap_attribution(events)
    assert a["gap_ms"] == 0.3
    by = {f["function"]: f["ms"] for f in a["functions"]}
    assert by["transformers/generation/utils.py:722 prepare_inputs_for_generation"] == 0.1
    assert by["transformers/generation/utils.py:3200 _sample"] == 0.2
    assert "<built-in method item of Tensor object>" not in by


def test_python_label():
    assert python_label(f"{TF}/generation/utils.py(395): __call__") == "transformers/generation/utils.py:395 __call__"
    assert python_label("<built-in method item>") == "<built-in method item>"


def device(idle_share, per_token):
    return {
        "idle": {
            "idle_share": idle_share,
            "idle_ms_per_token": 1.7,
            "busy_ms_per_token": 6.5,
            "idle_ms": 200.0,
            "idle_by_gap_ms": {"≥ 1 ms": 200.0},
        },  # fmt: skip
        "syncs": {
            "per_token": per_token,
            "workload": 128,
            "sites": [
                {
                    "site": "transformers/generation/utils.py:395 __call__",
                    "area": "transformers generation",
                    "count": 128,
                    "stack": ["transformers/generation/utils.py:395 __call__"],
                }
            ],
        },  # fmt: skip
        "attribution": {
            "functions": [
                {
                    "function": "transformers/generation/utils.py:722 prepare_inputs_for_generation",
                    "area": "transformers generation",
                    "ms": 1.0,
                    "share": 0.3,
                }
            ]
        },  # fmt: skip
    }


def test_findings_flag_a_sync_that_starves_the_gpu():
    found, passed = device_findings(device(0.2, 1.0))
    assert [f[0] for f in found] == ["warn"] and not passed
    assert "utils.py:395" in found[0][2] and "prepare_inputs_for_generation" in found[0][2]


def test_findings_idle_without_sync_is_a_launch_bound_note():
    found, _ = device_findings(device(0.3, 0.0))
    assert [f[0] for f in found] == ["info"]


def test_findings_sync_while_the_gpu_stays_busy_passes():
    found, passed = device_findings(device(0.02, 1.0))
    assert not found and passed


def test_time_report_without_python_pass_shows_the_device_section(tmp_path):
    profile = {"model_id": "m", "config": {}, "marks": [], "device": device(0.2, 1.0)}
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    build(tmp_path)
    page = (tmp_path / "time.html").read_text()
    assert "Does the GPU wait for the host?" in page and "The GPU waits for Python" in page


def python_summary(top_seconds):
    return {"groups": [{"name": "generations", "samples": 2000, "seconds": 20.0,
                        "by_area": {"(benchmark tool)": 10.0, "transformers generation": 10.0},
                        "self": [{"function": "transformers/generation/utils.py:395 __call__", "area": "x",
                                  "samples": 1, "seconds": top_seconds}], "inclusive": []}]}  # fmt: skip


def test_without_device_pass_a_dominant_line_is_pointed_at():
    from tperf.memory.report import time_findings

    found, _ = time_findings(python_summary(8.0))
    assert [f[0] for f in found] == ["info"] and "80%" in found[0][1]
    _, passed = time_findings(python_summary(1.0))
    assert any("single line" in p for p in passed)
    # the device pass measures it instead
    found, _ = time_findings(python_summary(8.0), device(0.2, 1.0))
    assert not found


def runtime(name, ts, dur, tid=1):
    return {"ph": "X", "cat": "cuda_runtime", "name": name, "ts": ts, "dur": dur, "tid": tid}


def test_gaps_outside_the_profiled_generation_are_ignored():
    events = [
        kernel(0, 100),
        kernel(400, 100),  # gap 100..400, inside the region
        kernel(900, 10),  # gap 500..900, after it
        {"ph": "X", "cat": "user_annotation", "name": "tperf generation", "ts": 0, "dur": 500},
        py(f"{TF}/generation/utils.py(3200): _sample", 0, 1000),
    ]
    assert gap_attribution(events)["gap_ms"] == 0.3


def test_blocking_time_is_charged_to_the_call_site_outside_torch():
    events = [
        kernel(0, 100),
        kernel(400, 100),
        py(f"{TF}/generation/utils.py(3200): _sample", 0, 1000),
        py(f"{TF}/generation/utils.py(390): __call__", 50, 60),
        py("/venv/site-packages/torch/_tensor.py(10): cpu", 55, 50),
        py("<built-in method cpu of Tensor object>", 56, 48),
        runtime("cudaMemcpyAsync", 57, 45),  # waited: a copy back that blocked
        runtime("cudaMemcpyAsync", 600, 3),  # did not
        runtime("cudaStreamSynchronize", 700, 30),  # under _sample itself
    ]
    b = gap_attribution(events)["blocking"]
    by = {s["site"]: (s["count"], s["ms"]) for s in b["sites"]}
    assert by["transformers/generation/utils.py:390 __call__"] == (1, 0.045)
    assert by["transformers/generation/utils.py:3200 _sample"] == (1, 0.03)
    assert abs(b["blocked_ms"] - 0.075) < 1e-9


def test_gap_stats_and_copy_directions():
    events = [
        kernel(0, 10),
        kernel(20, 10),  # gap 10
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)", "ts": 60, "dur": 10},  # gap 30
        kernel(170, 30),  # gap 100
    ]
    idle = gpu_idle(events, tokens=1)
    assert idle["gaps"] == 3 and idle["gap_mean_us"] == 140 / 3 and idle["gap_max_us"] == 100
    assert idle["d2h_share"] == 10 / 200 and idle["h2d_share"] == 0


def test_launch_delays_find_launches_onto_an_empty_queue():
    from tperf.memory.device import launch_delays

    def k(ts, c):
        return {**kernel(ts, 5), "args": {"correlation": c}}

    def launch(ts, c):
        return {**runtime("cudaLaunchKernel", ts, 2), "args": {"correlation": c}}

    # the first kernel starts 3 µs after its launch (empty queue), the next two wait behind it (queued)
    events = [launch(0, 1), k(3, 1), launch(1, 2), k(50, 2), launch(2, 3), k(80, 3)]
    d = launch_delays(events)
    assert d["launches"] == 3 and d["median_us"] == 49 and abs(d["empty_queue_share"] - 1 / 3) < 1e-9


def test_copy_direction_comes_from_the_device_event_when_correlated():
    def corr(e, c):
        return {**e, "args": {"correlation": c}}

    events = [
        kernel(0, 100),
        kernel(400, 100),
        py(f"{TF}/generation/utils.py(3200): _sample", 0, 1000),
        corr(runtime("cudaMemcpyAsync", 600, 5), 7),  # short, but back to the host: it waited
        corr({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)", "ts": 601, "dur": 1}, 7),
        corr(runtime("cudaMemcpyAsync", 700, 50), 8),  # long, but to the device: it did not
        corr({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pageable -> Device)", "ts": 701, "dur": 1}, 8),
    ]
    b = gap_attribution(events)["blocking"]
    assert [(s["count"], s["ms"]) for s in b["sites"]] == [(1, 0.005)]


def test_profiler_paths_and_py314_warnings_frames():
    from tperf.memory.device import short_path

    assert (
        python_label("transformers/generation/utils.py(393): __call__")
        == "transformers/generation/utils.py:393 __call__"
    )
    assert short_path("torch/_tensor.py") == "torch/_tensor.py"
    warn = ("/usr/lib/python3.14/_py_warnings.py", 230, "_showwarnmsg")
    s = summarize_syncs([[SAMPLE, STOP, TORCH, warn]], tokens=1, generations=1)
    assert s["sites"][0]["site"] == "transformers/generation/utils.py:395 __call__"


def test_time_report_tabs_have_addresses_and_gpu_activity_comes_first():
    from tperf.memory.report import render_time_body

    profile = {"model_id": "m", "config": {"attn_implementation": "sdpa"}, "marks": [], "device": device(0.2, 1.0)}
    python = {"rate": 100, "samples": 10, "seconds": 0.1, "groups": []}
    body = render_time_body(profile, python, {})
    assert body.index("href='#gpu-activity'") < body.index("href='#host-time'")
    assert "<section id='gpu-activity' class='pass-panel default'>" in body
    assert "<section id='host-time' class='pass-panel'>" in body


def test_extra_gpu_captures_are_versions_of_the_gpu_activity_panel():
    from tperf.memory.report import render_time_body

    own = {"model_id": "m", "config": {"attn_implementation": "sdpa"}, "marks": [], "device": device(0.2, 1.0)}
    compiled = {
        "model_id": "m",
        "config": {"attn_implementation": "sdpa", "compile_kwargs": {}},
        "device": device(0.02, 1.0),
    }
    python = {"rate": 100, "samples": 10, "seconds": 0.1, "groups": []}
    body = render_time_body(own, python, {}, [(compiled, {"kernel_timeline": "/benchmarks/memory/g-gpu/k.html"})])
    gpu = body[body.index("id='gpu-activity'") : body.index("id='host-time'")]
    assert "<legend>Capture</legend>" in gpu
    assert gpu.index("sdpa · compiled") < gpu.index("sdpa · eager (this profile)")
    assert "/benchmarks/memory/g-gpu/k.html" in gpu


def test_a_device_only_capture_builds_a_publishable_report(tmp_path):
    profile = {"model_id": "m", "config": {"attn_implementation": "sdpa", "compile_kwargs": {}}, "marks": [],
               "passes": ["device"], "device": device(0.2, 1.0)}  # fmt: skip
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    build(tmp_path)
    assert (tmp_path / "report.html").exists() and "Does the GPU wait" in (tmp_path / "time.html").read_text()
