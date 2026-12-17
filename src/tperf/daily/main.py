"""tperf.daily.main: benchmark the latest transformers main and publish it (runs on the bench host).

`tperf deploy` copies the tperf package to /opt/bench/src/tperf; bench-daily.timer runs this module as ubuntu with
/usr/bin/python3 -m tperf.daily.main and PYTHONPATH=/opt/bench/src (standard library only: the system python has no
third-party packages). The other host-side modules (tperf.common.record, tperf.common.noise_probe,
tperf.processors.bench, tperf.dashboard.build) and the harness (tperf.harness.run_benchmarks) run in the tbv2-venv with
the same PYTHONPATH: the harness is the deployed package's, the worktree of main only provides transformers' src/.
Results, work trees and scenarios are under /opt/bench/daily.
Manual run: PYTHONPATH=/opt/bench/src /usr/bin/python3 -m tperf.daily.main [suite...]   (default: every suite below)

Each suite runs RUNS times on its own GPU; suites on GPUs of different NUMA nodes run in parallel
(they share no cores, memory or PCIe). Per run: host tuning re-applied (once for all suites),
manifest, noise probe, fresh compile caches. Rows are published with source=main, label daily-<suite>.
Then the serve suites (SERVE_SUITES): tperf.serve.bench, a multi-turn chat on `transformers serve` from the worktree of
main (scenarios/serve-multiturn.jsonl), RUNS times on the suite's GPU once the GPU suites are done (the server shares
the node's cores), published with label daily-<suite> like the GPU suites.
Then the "processors" suite: tperf.processors.bench on scenarios/processors.jsonl, RUNS times, pinned to NCORES cores of
node 0 and GPU 0 (free once the GPU suites are done), published to processors/ with label daily-processors.
Then, once nothing timed runs any more, one memory profile per GPU suite (tperf.memory.profile: the suite's model,
shapes and first scenario, every allocation recorded), then one per serve suite (its conversation again, three times:
py-spy, the CUDA allocator's history and memray on the server, tperf.serve.bench --profile / --record ->
tperf.serve.report) and one of the processors suite (tperf.processors.profile), published to memory/<month>/<group>/
in the dataset and linked from the dashboard's daily points. MEMORY_PROFILE=0 skips them; a failed profile is logged
and fails nothing.
After each memory profile, GPU_CAPTURES: GPU activity captures of the suite's scenario in other configurations
(compiled ones record the Kernel Hub callers), published as <group>-gpu-<attn>-<mode>; the dashboard shows them in the
profile's time report as versions of its GPU activity. GPU_CAPTURES= skips them.
Skipped (exit 0) if a benchmark is already running on the host.
In a bench pod (KUBERNETES_SERVICE_HOST set, see docs/kubernetes.md) or a CI job container (TPERF_CONTAINER=1): the
host is tuned by its node, and the per-run page-cache drop is asked of the pod's tuner sidecar
(tperf/host/pod_tune.py) when it has one; cores come from the pod's cpuset; caches live under BENCH_CACHE (default
/opt/bench/cache, /mnt/cache on a VM).
Progress, for `tperf bisect worker` (which starts this run at 03:00 UTC and shows it in the dashboard's Bench queue):
a line "stages <n>" once the stages are known, then "stage <ok|failed>: <label>" as each one ends.

To try other settings the same way (e.g. a shorter run), without touching the daily series:
  MAIN_SHA=<commit> ARGS="-w 5 -i 10 -b 1 -s 128 -n 64" LABEL_PREFIX=check DASHBOARD_SPACE= \\
    PYTHONPATH=/opt/bench/src /usr/bin/python3 -m tperf.daily.main llama2-7b
"""

import argparse
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


D = Path("/opt/bench/daily")
SRC = "/opt/bench/src"  # the tperf package, deployed by `tperf deploy`
TF = "/opt/bench/transformers"
PY = "/opt/bench/tbv2-venv/bin/python"
HARNESS_VERSION = Path(SRC) / "tperf/harness/VERSION"  # written by `tperf deploy`
REPO_URL = "https://github.com/huggingface/transformers.git"
LOCK = "/tmp/bench-daily.lock"
# Set by tperf deploy from tperf.toml, in /opt/bench/tperf.env (EnvironmentFile of the service)
PUBLISH_REPO = os.environ.get("PUBLISH_REPO") or "hf-internal-testing/transformers-perf"
DASHBOARD_SPACE = os.environ.get("DASHBOARD_SPACE", "")  # off: results are browsed at transformers-ci /benchmarks
RUNS = int(os.environ.get("RUNS") or 3)
MAIN_SHA = os.environ.get("MAIN_SHA", "")  # commit to benchmark instead of the latest main
ARGS = os.environ.get("ARGS", "")  # tperf.harness.run_benchmarks arguments replacing the suites' own
LABEL_PREFIX = os.environ.get("LABEL_PREFIX") or "daily"  # rows are <prefix>-<suite>; the dashboard's are daily-*
NCORES = int(os.environ.get("NCORES") or 8)
GPU_NUMA_MAP = [int(n) for n in (os.environ.get("GPU_NUMA_MAP") or "0 0 0 0 1 1 1 1").split()]
MEMORY_PROFILE = os.environ.get("MEMORY_PROFILE", "1") != "0"
MEMORY_PROFILE_ARGS = os.environ.get("MEMORY_PROFILE_ARGS", "").split()  # extra tperf.memory.profile options
# GPU activity captures (tperf.memory.profile --device-only) per GPU suite after its memory profile, "<attn>:<compiled|
# eager>" each, published as <group>-gpu-<attn>-<mode> and shown in the profile's time report as versions of its GPU
# activity (compiled ones record the Kernel Hub callers). A capture with the profile's own configuration is skipped.
GPU_CAPTURES = os.environ.get(
    "GPU_CAPTURES", "sdpa:compiled flash_attention_2:compiled flash_attention_2:eager"
).split()
IN_POD = bool(os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("TPERF_CONTAINER"))  # or a CI job container
CACHE = os.environ.get("BENCH_CACHE") or ("/opt/bench/cache" if IN_POD else "/mnt/cache")
PROC_PYTHONPATH_EXTRA = "/opt/bench/proc-deps"  # torchvision and Pillow, not in the tbv2-venv

# suite name -> (GPU, or GPU group for tensor parallelism, model, bench args, scenarios file or None for --level 1).
# Single-GPU suites on different GPUs run at the same time; suites sharing a GPU (a one-GPU box) take turns; a suite
# with a GPU group (TP) runs alone after them.
SUITES = {
    "llama2-7b": ("0", "meta-llama/Llama-2-7b-hf", "-w 5 -i 10 -b 1 -s 128 -n 64", None),
    "gemma3-1b-sliding": (
        "4",
        "google/gemma-3-1b-it",
        "-w 5 -i 6 -b 1 -s 448 -n 128",
        D / "scenarios/sliding-window.jsonl",
    ),
    # Tensor parallel decode: eager (an all-reduce launched from Python per layer) and compiled (CUDA graphs), and
    # pipeline parallel decode over the same two GPUs (pp_size 2: one stage per GPU, activations sent between them)
    "llama2-7b-tp2": ("0,1", "meta-llama/Llama-2-7b-hf", "-w 5 -i 10 -b 1 -s 128 -n 64", D / "scenarios/tp.jsonl"),
    # FP8 decode (fine-grained FP8 kernels: Triton on sm_120, DeepGEMM is sm90/sm100 only) and its bf16 twin, for a box
    # whose GPU runs FP8 (sm >= 8.9; an A10G dequantizes to bf16 while loading). NVFP4 is left out: its sm_120 kernel
    # fails for M > 1 (prefill), see kernels-community/nvfp4-gemm.
    "qwen3-1.7b-fp8": ("0", "Qwen/Qwen3-1.7B-FP8", "-w 5 -i 10 -b 1 -s 128 -n 64", D / "scenarios/fp8.jsonl"),
    "qwen3-1.7b": ("0", "Qwen/Qwen3-1.7B", "-w 5 -i 10 -b 1 -s 128 -n 64", D / "scenarios/fp8.jsonl"),
    # The quantized load paths at a size where conversion work shows in `load`: a 9 GB fine-grained FP8 dense model,
    # and an MXFP4 MoE (32 experts, 13.8 GB; GPT-OSS has no sdpa, hence eager). Short generations: the load and a few
    # decode steps are what these watch.
    "qwen3-8b-fp8": ("0", "Qwen/Qwen3-8B-FP8", "-w 3 -i 6 -b 1 -s 128 -n 32", D / "scenarios/fp8.jsonl"),
    "gpt-oss-20b-mxfp4": ("0", "openai/gpt-oss-20b", "-w 2 -i 4 -b 1 -s 128 -n 32", D / "scenarios/mxfp4.jsonl"),
}
# Suites a box runs only when DAILY_SUITES names them (they need an FP8 GPU, or more memory than an A10G has)
OPT_IN = {"qwen3-1.7b-fp8", "qwen3-1.7b", "qwen3-8b-fp8", "gpt-oss-20b-mxfp4"}
NCCL_ENV = {"NCCL_CUMEM_HOST_ENABLE": "0"}  # see `tperf baselines p2p`

# serve suite name -> (gpu, model, scenario name in scenarios/serve-multiturn.jsonl)
SERVE_SUITES = {
    # gemma-3-1b-it cannot be served: its tokenizer_config names Gemma3Processor, which needs an
    # image processor the text-only repo does not ship, so `transformers serve` exits at load.
    "serve-qwen3-1.7b": ("4", "Qwen/Qwen3-1.7B", "chat"),
}


def box_gpus(spec: str) -> None:
    """SUITE_GPUS="<suite>=<gpu or group> ...": this box's GPUs for those suites (the defaults are an 8-GPU box's)."""
    for item in spec.split():
        name, _, gpus = item.partition("=")
        table = SUITES if name in SUITES else SERVE_SUITES if name in SERVE_SUITES else None
        if table is None or not gpus:
            raise SystemExit(f"SUITE_GPUS: unknown suite or no GPU in {item!r}")
        table[name] = (gpus, *table[name][1:])


box_gpus(os.environ.get("SUITE_GPUS", ""))

os.environ.update(
    PYTHONPATH=SRC,  # every child below runs tperf modules with `-m`
    HF_HOME=f"{CACHE}/hf",
    HF_TOKEN_PATH=os.environ.get("HF_TOKEN_PATH") or f"{Path.home()}/.cache/huggingface/token",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
)


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}", flush=True)


def git(*args: str, **kw) -> str:
    return subprocess.run(["git", "-C", TF, *args], check=True, text=True, capture_output=True, **kw).stdout.strip()


def tune_host() -> None:
    if not IN_POD:
        subprocess.run(
            ["sudo", "/usr/bin/python3", f"{SRC}/tperf/host/prepare.py", "apply"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return
    # A pod: the node is tuned; the page-cache drop is the tuner sidecar's (exit 3: this pod has none)
    tuner = subprocess.run(
        ["/usr/bin/python3", f"{SRC}/tperf/host/pod_tune.py", "apply"], text=True, capture_output=True
    )
    if tuner.returncode == 3:
        if not getattr(tune_host, "warned", False):
            log("no tuner sidecar in this pod: the page cache is not dropped between runs")
            tune_host.warned = True
    elif tuner.returncode:
        raise SystemExit(f"the tuner sidecar failed: {tuner.stdout.strip()}")


def cpus_for(node: int, slot: int = 0, cores: int = 0) -> str:
    """First hardware thread of `cores` (default NCORES) cores on a NUMA node, skipping its first core (housekeeping).
    Runs at the same time on one node take slots 0, 1, ...: each its own cores."""
    cores = cores or NCORES
    out = subprocess.run(["lscpu", "-p=CPU,CORE,NODE"], check=True, text=True, capture_output=True).stdout
    allowed = allowed_cpus()  # all CPUs on a VM, the cpuset in a pod
    rows = [[int(x) for x in line.split(",")[:3]] for line in out.splitlines() if line[:1].isdigit()]
    on_node = [(cpu, core) for cpu, core, n in rows if n == node]
    # the node's first core is housekeeping: skipped when it is ours (a VM), already outside the cpuset in a pod
    skip = on_node[0][1] if on_node and on_node[0][0] in allowed else None
    seen, cpus = set(), []
    for cpu, core in on_node:
        if cpu in allowed and core != skip and core not in seen:
            seen.add(core)
            cpus.append(str(cpu))
    picked = cpus[slot * cores : (slot + 1) * cores]
    if len(picked) < cores:
        raise SystemExit(f"NUMA node {node} has {len(cpus)} usable cores: not enough for slot {slot} of {cores}")
    return ",".join(picked)


def allowed_cpus() -> set[int]:
    """The CPUs this process may run on (Linux); every CPU where the call does not exist."""
    if hasattr(os, "sched_getaffinity"):
        return os.sched_getaffinity(0)
    return set(range(os.cpu_count() or 1))


def pin(cpus: str, node: int) -> list[str]:
    """numactl to `cpus`, and to `node`'s memory on a multi-node host (one node: nothing to bind, and a pod's seccomp
    profile refuses set_mempolicy)."""
    out = subprocess.run(["lscpu", "-p=NODE"], check=True, text=True, capture_output=True).stdout
    nodes = {line for line in out.splitlines() if line[:1].isdigit()}
    return ["numactl", f"--physcpubind={cpus}", *([f"--membind={node}"] if len(nodes) > 1 else [])]


def node_of(gpus: str) -> int:
    return GPU_NUMA_MAP[int(gpus.split(",")[0])]


def gpu_batches(suites: list[str], table: dict) -> list[list[str]]:
    """Suites that run at the same time: single-GPU suites on distinct GPUs together (a suite sharing a GPU with one
    already in a batch goes to the next batch), then each TP suite alone."""
    batches: list[list[str]] = []
    for s in [s for s in suites if "," not in table[s][0]]:
        batch = next((b for b in batches if all(table[o][0] != table[s][0] for o in b)), None)
        if batch is None:
            batches.append([s])
        else:
            batch.append(s)
    return batches + [[s] for s in suites if "," in table[s][0]]


def suite_shapes(args: str) -> list[str]:
    """The suite's shapes (-b/-s/-n); its warmup and iteration counts are for timing, not for a profile."""
    shapes = shlex.split(ARGS or args)
    return [x for i, x in enumerate(shapes) if x in ("-b", "-s", "-n") or (i and shapes[i - 1] in ("-b", "-s", "-n"))]


def gpu_captures(suite: str) -> list[tuple[str, str]]:
    """GPU_CAPTURES for a suite, (attn, "compiled" | "eager") each, without the one its memory profile already is (the
    first scenario of its file, else sdpa uncompiled: tperf.memory.profile's default)."""
    scen = SUITES[suite][3]
    own = {"attn_implementation": "sdpa"}
    if scen and Path(scen).is_file():
        own = next(json.loads(line) for line in Path(scen).read_text().splitlines() if line.startswith("{"))
    own_key = (
        own.get("attn_implementation", "sdpa"),
        "compiled" if own.get("compile_kwargs") is not None else "eager",
    )
    out = []
    for item in GPU_CAPTURES:
        attn, _, mode = item.partition(":")
        if mode in ("compiled", "eager") and (attn, mode) != own_key:
            out.append((attn, mode))
    return out


def default_suites() -> list[str]:
    """DAILY_SUITES (this box's, from /opt/bench/tperf.env), else every suite but the opt-in ones."""
    if os.environ.get("DAILY_SUITES"):
        return os.environ["DAILY_SUITES"].split()
    return [*(s for s in SUITES if s not in OPT_IN), *SERVE_SUITES, "processors", "rustlib"]


def slots(suites: list[str], table: dict) -> dict[str, int]:
    """Each suite's slot on its GPU's NUMA node, for suites that run at the same time."""
    taken: dict[int, int] = {}
    out = {}
    for s in suites:
        node = node_of(table[s][0])
        out[s] = taken.get(node, 0)
        taken[node] = out[s] + 1
    return out


def argv(*args: object) -> list[str]:
    return [str(a) for a in args]


def module(name: str) -> list[str]:
    """Run tperf.<name> in the tbv2-venv (PYTHONPATH must include SRC)."""
    return [PY, "-m", f"tperf.{name}"]


def last_line(args: list, prefix: str = "", **kw) -> bool:
    """Run a command, print the last line of its stdout (the summary); True on success."""
    p = subprocess.run(argv(*args), text=True, stdout=subprocess.PIPE, **kw)
    lines = p.stdout.splitlines()
    if lines:
        print(prefix + lines[-1], flush=True)
    return p.returncode == 0


class Daily:
    def __init__(self, stamp: str):
        self.stamp = stamp
        self.w = f"{D}/work/{stamp}"
        self.out = D / "results" / stamp
        self.sha = ""
        self.harness_version = ""

    def stage(self, label: str, ok: bool) -> None:
        print(f"stage {'ok' if ok else 'failed'}: {label}", flush=True)

    def start_suite(self, s: str, i: int, slot: int = 0) -> tuple[subprocess.Popen | None, str]:
        """Write the manifest and launch one run of a suite; returns its process (None if the manifest failed)."""
        group, model, args, scen = SUITES[s]
        args = ARGS or args
        gpu, tp = int(group.split(",")[0]), group.count(",") + 1
        node = node_of(group)
        cpus = cpus_for(node, slot, NCORES * tp)
        d = self.out / s / f"run{i}"
        cc = f"{CACHE}/compile-cache/daily-{self.stamp}-{s}-run{i}"
        scen_arg = ["--config-file", str(scen)] if scen else ["--level", "1"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(cc, ignore_errors=True)
        env = dict(
            os.environ,
            PYTHONPATH=f"{SRC}:{self.w}/src",
            TRANSFORMERS_DIR=self.w,
            BENCH_SOURCE="main",
            BENCH_PR="",
            BENCH_BRANCH="main",
            BENCH_HARNESS=self.harness_version,
            TORCHINDUCTOR_CACHE_DIR=f"{cc}/inductor",
            TRITON_CACHE_DIR=f"{cc}/triton",
        )
        logf = open(d / "run.log", "w")
        io = dict(cwd=d, env=env, stdout=logf, stderr=subprocess.STDOUT)
        manifest = subprocess.run(
            argv(*module("common.record"), "manifest", "--out", d / "manifest.json", "--gpu", gpu,
             "--cpus", cpus, "--numa-node", node, "--model", model, "--bench-args", f"{args} {shlex.join(scen_arg)}" + (f" --enable-tp --nproc-per-node {tp}" if tp > 1 else ""),
             "--group", f"{self.stamp}-{LABEL_PREFIX}-{s}", "--run", i, "--label", f"{LABEL_PREFIX}-{s}"),
            **io,
        )  # fmt: skip
        if manifest.returncode:
            logf.close()
            return None, cc
        io["env"] = dict(env, CUDA_VISIBLE_DEVICES=group)
        launch, tp_args = [PY], []
        if tp > 1:
            # --standalone picks a free rendezvous port
            launch = [PY, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", tp]
            tp_args = ["--enable-tp"]
            io["env"].update(NCCL_ENV, OMP_NUM_THREADS=str(NCORES))
        proc = subprocess.Popen(
            argv(*pin(cpus, node),
             *module("common.noise_probe"), "--cpus", cpus, "--gpu", gpu, "--out", d / "probe.json", "--",
             *launch, "-m", "tperf.harness.run_benchmarks", "--output-dir", d, "--model-id", model, *shlex.split(args),
             *scen_arg, *tp_args, "--no-gpu-monitoring", "--commit-id", self.sha, "--log-level", "WARNING"),
            **io,
        )  # fmt: skip
        logf.close()  # the child has its own copy
        return proc, cc

    def run_gpu_suites(self, suites: list[str]) -> bool:
        """Each batch of gpu_batches RUNS times: single-GPU suites on distinct GPUs at the same time (each on its own
        cores), suites sharing a GPU in turn, then each TP suite alone."""
        return all([self.run_batch(b) for b in gpu_batches(suites, SUITES)])

    def run_batch(self, suites: list[str]) -> bool:
        ok = True
        slot = slots(suites, SUITES)
        for i in range(1, RUNS + 1):
            log(f"run {i}/{RUNS}: {' '.join(suites)}")
            tune_host()
            # Manifests first, then all suites at once, so no manifest is taken while another suite runs
            started = [(s, *self.start_suite(s, i, slot[s])) for s in suites]
            run_ok = True
            for s, proc, cc in started:
                if proc is None or proc.wait():
                    log(f"error: {s} run {i} failed, see {self.out}/{s}/run{i}/run.log")
                    ok = run_ok = False
                shutil.rmtree(cc, ignore_errors=True)
            self.stage(f"GPU suites ({', '.join(suites)}), run {i}/{RUNS}", run_ok)
        return ok

    def run_memory_profiles(self, suites: list[str]) -> None:
        """One memory profile per suite, each on its suite's GPU, at once when their GPUs differ, then published.
        Informative only."""
        for batch in gpu_batches([s for s in suites if "," not in SUITES[s][0]], SUITES):  # no TP profile
            self.run_memory_batch(batch)
            self.run_gpu_captures(batch)

    def run_gpu_captures(self, suites: list[str]) -> None:
        """GPU_CAPTURES for each suite whose memory profile ran: one device pass each, suites in parallel when their
        GPUs differ, captures of one suite in turn. Informative only."""
        todo = {s: gpu_captures(s) for s in suites if (self.out / s / "memory" / "report.html").exists()}
        slot = slots(list(todo), SUITES)
        for i in range(max((len(c) for c in todo.values()), default=0)):
            procs = []
            for s, captures in todo.items():
                if i >= len(captures):
                    continue
                attn, mode = captures[i]
                gpu, model, args, _ = SUITES[s]
                d = self.out / s / f"gpu-{attn}-{mode}"
                d.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, PYTHONPATH=f"{SRC}:{self.w}/src", CUDA_VISIBLE_DEVICES=str(gpu))
                with open(d / "profile.log", "w") as logf:
                    proc = subprocess.Popen(
                        argv(*pin(cpus_for(node_of(gpu), slot[s]), node_of(gpu)),
                         *module("memory.profile"),
                         "--model-id", model, "--out", d, "--device-only", "--attn", attn, *suite_shapes(args),
                         *(["--compile-mode", "default"] if mode == "compiled" else [])),
                        cwd="/tmp", env=env, stdout=logf, stderr=subprocess.STDOUT,
                    )  # fmt: skip
                procs.append((s, d, proc))
            for s, d, proc in procs:
                if proc.wait() or not (d / "report.html").exists():
                    log(f"warning: GPU capture {d.name} of {s} failed, see {d}/profile.log")
                    continue
                group = f"{self.stamp}-{LABEL_PREFIX}-{s}-{d.name}"
                if not last_line([*module("memory.publish"), d, "--repo", PUBLISH_REPO, "--group", group], f"{s}: "):
                    log(f"warning: publishing GPU capture {d.name} of {s} failed")

    def run_memory_batch(self, suites: list[str]) -> None:
        procs = []
        slot = slots(suites, SUITES)
        for s in suites:
            gpu, model, args, scen = SUITES[s]
            node = node_of(gpu)
            keep = suite_shapes(args)
            d = self.out / s / "memory"
            d.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONPATH=f"{SRC}:{self.w}/src", CUDA_VISIBLE_DEVICES=str(gpu))
            with open(self.out / s / "memory.log", "w") as logf:
                proc = subprocess.Popen(
                    argv(*pin(cpus_for(node, slot[s]), node),
                     *module("memory.profile"),
                     "--model-id", model, "--out", d, "--no-keep-snapshot", "--python-native-load", *keep, *MEMORY_PROFILE_ARGS,
                     *(["--config-file", scen, "--scenario-index", 0] if scen else [])),
                    cwd="/tmp", env=env, stdout=logf, stderr=subprocess.STDOUT,
                )  # fmt: skip
            procs.append((s, d, proc))
        for s, d, proc in procs:
            failed = proc.wait()
            if not (d / "report.html").exists():
                log(f"warning: memory profile of {s} failed, see {self.out}/{s}/memory.log")
                continue
            if failed:  # a pass failed, the report has the others and says which: published anyway
                log(f"warning: memory profile of {s} is partial, see {self.out}/{s}/memory.log")
            group = f"{self.stamp}-{LABEL_PREFIX}-{s}"
            if not last_line([*module("memory.publish"), d, "--repo", PUBLISH_REPO, "--group", group], f"{s}: "):
                log(f"warning: publishing the memory profile of {s} failed")

    def run_serve_profiles(self, suites: list[str]) -> None:
        """One profile per serve suite, one after the other on the suite's GPU, then published. Informative only: its
        conversation three more times, one recorder each (py-spy on the server, its CUDA allocator's history, memray:
        tperf.serve.bench --profile / --record gpu / --record host), as one report (tperf.serve.report)."""
        scen = D / "scenarios/serve-multiturn.jsonl"
        names = [json.loads(line).get("name") for line in scen.read_text().splitlines() if line.startswith("{")]
        for s in suites:
            gpu, model, name = SERVE_SUITES[s]
            if name not in names:
                continue
            node = node_of(gpu)
            d = self.out / s / "profile"
            d.mkdir(parents=True, exist_ok=True)
            env = dict(
                os.environ, PYTHONPATH=f"{SRC}:{self.w}/src", TRANSFORMERS_DIR=self.w, HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS=str(NCORES), CUDA_VISIBLE_DEVICES=str(gpu),
            )  # fmt: skip
            with open(self.out / s / "profile.log", "w") as logf:
                io = dict(cwd="/tmp", env=env, stdout=logf, stderr=subprocess.STDOUT)
                passes = {}
                for name_, flag in (
                    ("serve", ["--profile"]),
                    ("gpu", ["--record", "gpu"]),
                    ("host", ["--record", "host"]),
                ):
                    pass_rc = subprocess.run(
                        argv(*pin(cpus_for(node), node),
                         *module("serve.bench"), "--model-id", model, "--out", d / name_, "--python", PY,
                         "--commit", self.sha, "--config-file", scen, "--scenario-index", names.index(name), *flag),
                        **io,
                    ).returncode  # fmt: skip
                    if pass_rc:
                        log(f"warning: serve profile of {s}: the {name_} pass failed, see {self.out}/{s}/profile.log")
                    passes[name_] = not pass_rc
                rc = 1
                if passes["serve"]:  # the time report is the base the recordings join
                    extra = [x for k in ("gpu", "host") if passes[k] for x in (f"--{k}", d / k)]
                    rc = subprocess.run(argv(*module("serve.report"), d / "serve", d, *extra), **io).returncode
            if rc or not (d / "report.html").exists():
                log(f"warning: serve profile of {s} failed, see {self.out}/{s}/profile.log")
                continue
            group = f"{self.stamp}-{LABEL_PREFIX}-{s}"
            if not last_line([*module("memory.publish"), d, "--repo", PUBLISH_REPO, "--group", group], f"{s}: "):
                log(f"warning: publishing the serve profile of {s} failed")

    def run_processors_profile(self) -> None:
        """Memory and time profile of the processors suite (tperf.processors.profile), on its cores and GPU 0, then
        published like the GPU suites' profiles. Informative only."""
        d = self.out / "processors" / "profile"
        d.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=f"{SRC}:{self.w}/src:{PROC_PYTHONPATH_EXTRA}", OMP_NUM_THREADS=str(NCORES),
                   CUDA_VISIBLE_DEVICES="0")  # fmt: skip
        with open(self.out / "processors" / "profile.log", "w") as logf:
            rc = subprocess.run(
                argv("numactl", f"--physcpubind={cpus_for(0)}", "--membind=0", *module("processors.profile"),
                 "--scenarios", D / "scenarios/processors.jsonl", "--out", d, "--threads", NCORES,
                 "--commit", self.sha),
                cwd="/tmp", env=env, stdout=logf, stderr=subprocess.STDOUT,
            ).returncode  # fmt: skip
        if rc or not (d / "report.html").exists():
            log(f"warning: processors profile failed, see {self.out}/processors/profile.log")
            return
        group = f"{self.stamp}-{LABEL_PREFIX}-processors"
        if not last_line([*module("memory.publish"), d, "--repo", PUBLISH_REPO, "--group", group], "processors: "):
            log("warning: publishing the processors profile failed")

    def run_serve(self, s: str) -> bool:
        """All runs of one serve suite (tperf.serve.bench on the worktree of main), then publish them."""
        gpu, model, name = SERVE_SUITES[s]
        node = node_of(gpu)
        cpus = cpus_for(node)
        scen = D / "scenarios/serve-multiturn.jsonl"
        names = [json.loads(line).get("name") for line in scen.read_text().splitlines() if line.startswith("{")]
        if name not in names:
            log(f"error: no serve scenario {name!r} in {scen}")
            return False
        runs = []
        for i in range(1, RUNS + 1):
            log(f"{s} run {i}/{RUNS}")
            tune_host()
            d = self.out / s / f"run{i}"
            d.mkdir(parents=True, exist_ok=True)
            env = dict(
                os.environ, PYTHONPATH=f"{SRC}:{self.w}/src", TRANSFORMERS_DIR=self.w, BENCH_SOURCE="main",
                BENCH_PR="", BENCH_BRANCH="main", BENCH_HARNESS=self.harness_version, HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS=str(NCORES),
            )  # fmt: skip
            with open(d / "run.log", "w") as logf:
                io = dict(cwd=d, env=env, stdout=logf, stderr=subprocess.STDOUT)
                manifest = subprocess.run(
                    argv(*module("common.record"), "manifest", "--out", d / "manifest.json", "--gpu", gpu,
                     "--cpus", cpus, "--numa-node", node, "--model", model, "--bench-args", f"serve {name}",
                     "--group", f"{self.stamp}-{LABEL_PREFIX}-{s}", "--run", i, "--label", f"{LABEL_PREFIX}-{s}"),
                    **io,
                )  # fmt: skip
                if manifest.returncode:
                    log(f"error: {s} run {i} manifest failed, see {d}/run.log")
                    return False
                io["env"] = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
                rc = subprocess.run(
                    argv(*pin(cpus, node),
                     *module("common.noise_probe"), "--cpus", cpus, "--gpu", gpu, "--out", d / "probe.json", "--",
                     *module("serve.bench"), "--model-id", model, "--out", d / "serve", "--python", PY,
                     "--commit", self.sha, "--config-file", scen, "--scenario-index", names.index(name)),
                    **io,
                ).returncode  # fmt: skip
            if rc or not (d / "serve" / "results.json").exists():
                log(f"error: {s} run {i} failed, see {d}/run.log")
                self.stage(f"{s}, run {i}/{RUNS}", False)
                return False
            self.stage(f"{s}, run {i}/{RUNS}", True)
            runs.append(d)
        return last_line([*module("common.record"), "publish", *runs, "--repo", PUBLISH_REPO], f"{s}: ")

    def run_processors(self) -> bool:
        """All runs of the processors suite, then publish them as one group."""
        cpus = cpus_for(0)
        scen = D / "scenarios/processors.jsonl"
        env = dict(os.environ, PYTHONPATH=f"{SRC}:{self.w}/src:{PROC_PYTHONPATH_EXTRA}")
        # Processors and the encoders' weights, downloaded once, not timed
        download = f"""import json
from huggingface_hub import snapshot_download
from transformers import AutoProcessor
scenarios = [json.loads(l) for l in open({str(scen)!r}) if l.startswith('{{')]
for m in {{s['model'] for s in scenarios}}: AutoProcessor.from_pretrained(m)
for m in {{s['model'] for s in scenarios if s.get('stage', 'processor') != 'processor'}}:
    snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt'])"""
        quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if subprocess.run([PY, "-c", download], env=env, **quiet).returncode:
            return False
        run_env = dict(env, OMP_NUM_THREADS=str(NCORES), CUDA_VISIBLE_DEVICES="0")
        dirs = []
        for i in range(1, RUNS + 1):
            log(f"processors run {i}/{RUNS}")
            tune_host()
            d = self.out / "processors" / f"run{i}"
            d.mkdir(parents=True, exist_ok=True)
            dirs.append(d)
            with open(d / "run.log", "w") as logf:
                rc = subprocess.run(
                    argv(*pin(cpus, 0), *module("processors.bench"),
                     "--scenarios", scen, "--output-dir", d, "--threads", NCORES),
                    cwd="/tmp", env=run_env, stdout=logf, stderr=subprocess.STDOUT,
                ).returncode  # fmt: skip
            self.stage(f"processors, run {i}/{RUNS}", not rc)
            if rc:
                log(f"error: processors run {i} failed, see {d}/run.log")
                return False
        pub_env = dict(env, TRANSFORMERS_DIR=self.w, BENCH_SOURCE="main", BENCH_BRANCH="main")
        return last_line(
            [*module("common.record"), "publish-processors", *dirs, "--repo", PUBLISH_REPO,
             "--group", f"{self.stamp}-{LABEL_PREFIX}-processors", "--label", f"{LABEL_PREFIX}-processors",
             "--gpu", "0", "--cpus", cpus],
            "processors: ", cwd="/tmp", env=pub_env,
        )  # fmt: skip

    def run_rustlib(self) -> bool:
        """The Rust-library microbenchmarks (tperf.rustlib.run), CPU-only, pinned to node 0, then published. RUNS
        internal repeats in one tuned process; the GPU is not used."""
        cpus = cpus_for(0)
        scen = D / "scenarios/rustlib.jsonl"
        d = self.out / "rustlib"
        d.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=f"{SRC}:{self.w}/src", OMP_NUM_THREADS=str(NCORES))
        log("rustlib")
        tune_host()
        with open(d / "run.log", "w") as logf:
            rc = subprocess.run(
                argv(*pin(cpus, 0),
                 *module("rustlib.run"), RUNS, f"{LABEL_PREFIX}-rustlib", "--scenarios", scen, "--out", d),
                cwd="/tmp", env=env, stdout=logf, stderr=subprocess.STDOUT,
            ).returncode  # fmt: skip
        self.stage("rustlib", not rc)
        if rc or not (d / "rustlib.jsonl").exists():
            log(f"error: rustlib failed, see {d}/run.log")
            return False
        pub_env = dict(env, TRANSFORMERS_DIR=self.w, BENCH_SOURCE="main", BENCH_BRANCH="main")
        return last_line(
            [*module("common.record"), "publish-rustlib", d, "--repo", PUBLISH_REPO,
             "--group", f"{self.stamp}-{LABEL_PREFIX}-rustlib", "--label", f"{LABEL_PREFIX}-rustlib", "--cpus", cpus],
            "rustlib: ", cwd="/tmp", env=pub_env,
        )  # fmt: skip

    def run(self, suites: list[str]) -> int:
        gpu_suites = [s for s in suites if s in SUITES]
        serve_suites = [s for s in suites if s in SERVE_SUITES]
        self.out.mkdir(parents=True, exist_ok=True)

        # --- Latest main ---
        git("fetch", "-q", REPO_URL, "+main:refs/daily/main")
        self.sha = git("rev-parse", MAIN_SHA or "refs/daily/main")
        git("worktree", "add", "-q", "--detach", self.w, self.sha)
        subject = subprocess.run(
            ["git", "-C", self.w, "log", "-1", "--format=%s"], check=True, text=True, capture_output=True
        ).stdout.strip()
        log(f"main {self.sha[:10]}: {subject}")
        self.harness_version = HARNESS_VERSION.read_text().strip()
        log(f"harness {self.harness_version}")

        for model in dict.fromkeys([*(SUITES[s][1] for s in gpu_suites), *(SERVE_SUITES[s][1] for s in serve_suites)]):
            subprocess.run(["/opt/bench/tbv2-venv/bin/hf", "download", model], check=True, stdout=subprocess.DEVNULL)

        stages = (
            RUNS * len(gpu_batches(gpu_suites, SUITES))
            + RUNS * len(serve_suites)
            + (RUNS if "processors" in suites else 0)
            + (1 if "rustlib" in suites else 0)
        )
        profiled = gpu_suites or serve_suites or "processors" in suites
        stages += 1 + (1 if MEMORY_PROFILE and profiled else 0)  # publishing, profiles
        print(f"stages {stages}", flush=True)
        ok = self.run_gpu_suites(gpu_suites) if gpu_suites else True
        for s in serve_suites:
            if not self.run_serve(s):
                log(f"error: {s} failed")
                ok = False
        if "processors" in suites and not self.run_processors():
            log("error: processors failed")
            ok = False
        if "rustlib" in suites and not self.run_rustlib():
            log("error: rustlib failed")
            ok = False
        published = True
        for s in gpu_suites:
            runs = sorted((self.out / s).glob("run*"))
            if not last_line([*module("common.record"), "publish", *runs, "--repo", PUBLISH_REPO], f"{s}: "):
                log(f"error: publishing {s} failed")
                ok = published = False
        self.stage("publish to the dataset", published)
        if MEMORY_PROFILE and profiled:
            log("memory profiles")
            if gpu_suites:
                self.run_memory_profiles(gpu_suites)
            # After the GPU suites' profiles: a serve suite can share their GPU, processors use GPU 0
            self.run_serve_profiles(serve_suites)
            if "processors" in suites:
                self.run_processors_profile()
            self.stage("memory profiles", True)
        if DASHBOARD_SPACE:
            dash = [*module("dashboard.build"), "--dataset", PUBLISH_REPO,
                    "--out", D / "dashboard", "--publish", DASHBOARD_SPACE]  # fmt: skip
            if not last_line(dash):
                log("error: dashboard update failed")
                ok = False
        # Raw files are in the dataset; keep a month of them here
        for p in (D / "results").iterdir():
            if (time.time() - p.stat().st_mtime) // 86400 > 30:
                shutil.rmtree(p, ignore_errors=True)
        return 0 if ok else 1

    def cleanup(self) -> None:
        subprocess.run(["git", "-C", TF, "worktree", "remove", "--force", self.w], stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", TF, "worktree", "prune"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("suites", nargs="*", help=f"default: DAILY_SUITES, else {' '.join(default_suites())}")
    a = p.parse_args(argv)
    suites = a.suites or default_suites()
    unknown = [s for s in suites if s not in ("processors", "rustlib") and s not in SUITES and s not in SERVE_SUITES]
    if unknown:
        p.error(f"unknown suite(s): {' '.join(unknown)}")

    lock = open(LOCK, "w")  # held until exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another daily run holds the lock, skipping")
        return 0
    if subprocess.run(["pgrep", "-f", "run_benchmarks"], stdout=subprocess.DEVNULL).returncode == 0:
        log("a benchmark is already running on this host, skipping")
        return 0

    daily = Daily(datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    try:
        failed = daily.run(suites)
    finally:
        daily.cleanup()
    log(f"done (failed={failed})")
    return failed


if __name__ == "__main__":
    sys.exit(main())
