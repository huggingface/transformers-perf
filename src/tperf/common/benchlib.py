"""Helpers shared by the commands that drive the bench host from a workstation (tperf ab, tperf generation run, ...).

Remote commands are built as argument lists and quoted with shlex.join; `ssh` runs them on HOST. Each run copies the
tperf package, the harness included, to its own directory on the host (`push_package(f"{rdir}/src")`) and runs its
host-side modules from there with `env PYTHONPATH=<rdir>/src[:...] <python> -m tperf.<module>` (`remote_module`), so it
never replaces the copy the daily run uses (REMOTE_SRC, written only by `tperf deploy`). The modules the host's system
python runs (tperf.daily.main, tperf.host.prepare, tperf.host.install, tperf.baselines.nccl_launch) only use the
standard library.

A bench box can also be a Kubernetes pod (the image built from tperf/host/install.py, see docs/kubernetes.md):
HOST=k8s://<context>/<namespace>/<pod>. Then SSH is tperf/common/kexec.py (`kubectl exec -i`, same semantics), files
move as tar streams instead of scp/rsync, and tuning is the node's (isolated cores, exclusive cpuset, GPU clocks)
plus a page-cache drop by the pod's tuner sidecar (tperf/host/pod_tune.py), if it has one: the benchmark container is
unprivileged. HOST=local is the same from inside the pod (the queue worker): commands run here, no ssh to localhost.
"""

import functools
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NoReturn


PKG_SRC = Path(__file__).resolve().parents[2]  # the directory holding the tperf package (src/ in the checkout)


def _repo_root() -> Path:
    """The checkout this package runs from (editable install, or PYTHONPATH=src), else the current directory."""
    root = PKG_SRC.parent
    return root if (root / "pyproject.toml").is_file() and (root / "src/tperf").is_dir() else Path.cwd()


ROOT = _repo_root()  # repository root: scenarios/, patches/, results/


def _load_config() -> dict:
    """tperf.toml (not committed, see tperf.example.toml): $TPERF_CONFIG, the checkout, or ~/.config/tperf/config.toml."""
    import tomllib

    for path in (os.environ.get("TPERF_CONFIG"), ROOT / "tperf.toml", Path.home() / ".config/tperf/config.toml"):
        if path and Path(path).is_file():
            with open(path, "rb") as f:
                return tomllib.load(f)
    return {}


CONFIG = _load_config()
HOST = os.environ.get("HOST") or CONFIG.get("host", {}).get("ssh", "")  # user@address of the bench host
# Where results are published; the public defaults are overridden in tperf.toml
DATASET = CONFIG.get("hub", {}).get("dataset", "hf-internal-testing/transformers-perf")
# The results are browsed in the Transformers CI dashboard (/benchmarks), which reads the dataset; the old static Space
# is rebuilt only when one is configured
DASHBOARD_SPACE = CONFIG.get("hub", {}).get("dashboard_space", "")
LOCAL = HOST == "local"  # this machine is the bench box (the worker in a pod, or a CI job container)
# A container tuned from outside (a Kubernetes pod, or TPERF_CONTAINER=1: a GitHub Actions job container on a bench
# runner): no root, the page cache is dropped by a tuner sidecar (tperf/host/pod_tune.py), never by prepare.py
IN_CONTAINER = bool(os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("TPERF_CONTAINER"))
# the bench box is a pod: reached with kubectl exec, or this one
KUBE = HOST.startswith("k8s://") or (LOCAL and IN_CONTAINER)
SSH = [sys.executable, str(PKG_SRC / "tperf/common/kexec.py")] if KUBE or LOCAL else ["ssh", "-o", "BatchMode=yes"]
# Caches on the host (Hub downloads, compile caches): an instance-store mount on a VM; inside a pod, its own disk
CACHE = CONFIG.get("host", {}).get("cache") or ("/opt/bench/cache" if KUBE else "/mnt/cache")
TF = "/opt/bench/transformers"  # transformers clone on the host (worktrees of the commits under test)
PY = "/opt/bench/tbv2-venv/bin/python"  # harness environment on the host
HF_CLI = "/opt/bench/tbv2-venv/bin/hf"
REMOTE_SRC = "/opt/bench/src"  # the deployed tperf package the daily run uses (`tperf deploy`), for PYTHONPATH
REPO_URL = "https://github.com/huggingface/transformers.git"
DAILY_LOCK = "/tmp/bench-daily.lock"  # held by the daily run, and by every run that uses the GPUs
# Hub cache and token on the host
HF_ENV = {
    "HF_HOME": f"{CACHE}/hf",
    "HF_TOKEN_PATH": CONFIG.get("host", {}).get(
        "hf_token_path", f"/home/{HOST.partition('@')[0] if '@' in HOST else 'ubuntu'}/.cache/huggingface/token"
    ),
    "HF_HUB_DISABLE_PROGRESS_BARS": 1,
}
GPU_NUMA_MAP = [int(n) for n in os.environ.get("GPU_NUMA_MAP", "0 0 0 0 1 1 1 1").split()]


def log(msg: str) -> None:
    print(f"\033[1;34m==>\033[0m {msg}", flush=True)


def die(msg: str) -> NoReturn:
    sys.exit(msg)


def cmd(args: Sequence[object]) -> str:
    """Quote an argument list for the remote shell."""
    return shlex.join(str(a) for a in args)


def env_args(env: Mapping[str, object]) -> list[str]:
    """`env K=V ...` prefix for a remote command."""
    return ["env", *(f"{k}={v}" for k, v in env.items())]


def require_host() -> str:
    if not HOST:
        die(
            'no bench host: set [host] ssh = "user@address" in tperf.toml (see tperf.example.toml), or HOST=user@address'
        )
    return HOST


def ssh(remote: str | Sequence[object], *, check: bool = True, capture: bool = False, stdin=None, stdout=None,
        host: str | None = None) -> subprocess.CompletedProcess:  # fmt: skip
    """Run a command on the host. A list is quoted; a string is passed to the remote shell as is."""
    remote = remote if isinstance(remote, str) else cmd(remote)
    return subprocess.run(
        [*SSH, host or require_host(), remote],
        check=check,
        text=True,
        stdin=stdin,
        stdout=subprocess.PIPE if capture else stdout,
    )


def ssh_out(remote: str | Sequence[object]) -> str:
    """Stdout of a remote command, stripped."""
    return ssh(remote, capture=True).stdout.strip()


# Tar streams to and from a pod (no scp or rsync in it). COPYFILE_DISABLE keeps macOS tar from adding ._ files;
# GNU tar on the host is told to ignore the extended headers (macOS xattrs) it does not know.
LOCAL_TAR_ENV = {**os.environ, "COPYFILE_DISABLE": "1"}
UNTAR = "tar --warning=no-unknown-keyword --no-same-owner -xf -"


def pipe(producer: Sequence[object], consumer: Sequence[object]) -> None:
    """Run `producer | consumer` (argument lists), raising CalledProcessError if either fails."""
    with subprocess.Popen(list(map(str, producer)), stdout=subprocess.PIPE, env=LOCAL_TAR_ENV) as p:
        c = subprocess.run(list(map(str, consumer)), stdin=p.stdout, env=LOCAL_TAR_ENV)
        p.stdout.close()
    for proc, args in ((p, producer), (c, consumer)):
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, list(map(str, args)))


def remote(command: str) -> list[str]:
    """The local argument list running `command` on the host (ssh, or kubectl exec for a pod)."""
    return [*SSH, require_host(), command]


def scp_to(sources: Sequence[Path | str], dest: str) -> None:
    """Copy local files to the host: to `dest` itself for one source, into the directory `dest` for several (or when
    it ends with /), like scp."""
    if not (KUBE or LOCAL):
        subprocess.run(["scp", "-q", *map(str, sources), f"{require_host()}:{dest}"], check=True)
        return
    into = len(sources) > 1 or dest.endswith("/")
    for src in sources:
        target = f"{dest.rstrip('/')}/{Path(src).name}" if into else dest
        with open(src, "rb") as f:
            subprocess.run(remote(f"cat >{shlex.quote(target)}"), stdin=f, check=True)


def scp_from(source: str, dest: Path | str, recursive: bool = False) -> None:
    """Copy a host file (or directory, with recursive) to dest: into it when it is a local directory, like scp."""
    if not (KUBE or LOCAL):
        subprocess.run(
            ["scp", "-q", *(["-r"] if recursive else []), f"{require_host()}:{source}", str(dest)], check=True
        )
        return
    parent, name = os.path.split(source.rstrip("/"))
    if Path(dest).is_dir():
        pipe(remote(cmd(["tar", "-C", parent or "/", "-cf", "-", name])), ["tar", "-xf", "-", "-C", dest])
    elif recursive:
        die(f"scp_from: {dest} is not a directory")
    else:
        with open(dest, "wb") as f:
            subprocess.run(remote(cmd(["cat", source])), stdout=f, check=True)


def fetch_results(rdir: str, dest: Path | str) -> None:
    """Copy the contents of a remote run directory to dest, without the package pushed into it (rdir/src)."""
    if KUBE or LOCAL:
        Path(dest).mkdir(parents=True, exist_ok=True)
        pipe(remote(cmd(["tar", "-C", rdir, "--exclude=./src", "-cf", "-", "."])), ["tar", "-xf", "-", "-C", dest])
        return
    subprocess.run(
        ["rsync", "-a", "--exclude=/src/", "-e", " ".join(SSH), f"{require_host()}:{rdir}/", f"{dest}/"], check=True
    )


# What a pod can say about its tuning: the node's kernel command line (isolcpus, irqaffinity), the cores it was given
# and the GPU's clocks and throttle reasons
POD_STATUS = (
    "echo 'Kubernetes pod: not tuned from here (the node is; no root to drop caches or lock clocks)'; "
    "echo; echo 'Kernel command line:'; cat /proc/cmdline; "
    'echo; echo "cpuset: $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null)"; '
    'echo "cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"; echo; '
    "nvidia-smi --query-gpu=index,name,driver_version,persistence_mode,clocks.sm,clocks.applications.graphics,"
    "clocks.max.sm,power.limit,clocks_event_reasons.active --format=csv"
)


def tune_host(action: str = "apply") -> str:
    """Run tperf/host/prepare.py <action> on the host as root (drop caches, lock clocks, ...); returns its output.

    A pod is tuned by its node; apply asks the pod's tuner sidecar to drop the page cache (tperf/host/pod_tune.py),
    revert does nothing, status describes what the node gives it."""
    if KUBE:
        if action == "revert":
            return ""
        with open(PKG_SRC / "tperf/host/pod_tune.py") as f:
            tuner = ssh(["python3", "-", action], stdin=f, capture=True, check=False)
        if tuner.returncode == 3:  # no sidecar in this pod
            _warn_untuned()
        elif tuner.returncode:
            die(f"the tuner sidecar failed: {tuner.stdout.strip()}")
        return ssh(POD_STATUS, capture=True).stdout + tuner.stdout if action == "status" else tuner.stdout
    with open(PKG_SRC / "tperf/host/prepare.py") as f:
        return ssh(["sudo", "python3", "-", action], stdin=f, capture=True).stdout


@functools.cache
def _warn_untuned() -> None:
    print(f"note: {HOST} is a pod without a tuner sidecar: the page cache is not dropped between runs",
          file=sys.stderr)  # fmt: skip


def push_package(remote_src: str) -> str:
    """Copy this tperf package, the harness included, to <remote_src>/tperf on the host; return the harness version.

    Workstation runs push to their own run directory (e.g. f"{rdir}/src") and put it first in the PYTHONPATH of every
    module they run there (`remote_module`): the daily run's copy (REMOTE_SRC) is only replaced by `tperf deploy`.
    The harness version (`tperf harness version`) is written to <remote_src>/tperf/harness/VERSION.
    """
    version = harness_version()
    if KUBE or LOCAL:
        dest = f"{remote_src}/tperf"
        pipe(
            ["tar", "-C", PKG_SRC / "tperf", "--exclude=__pycache__", "-cf", "-", "."],
            remote(f"rm -rf {shlex.quote(dest)} && mkdir -p {shlex.quote(dest)} && {UNTAR} -C {shlex.quote(dest)}"),
        )
        ssh(f"echo {shlex.quote(version)} >{shlex.quote(remote_src)}/tperf/harness/VERSION")
        return version
    ssh(["mkdir", "-p", f"{remote_src}/tperf"])
    subprocess.run(
        ["rsync", "-a", "--delete", "--exclude=__pycache__", "-e", " ".join(SSH), f"{PKG_SRC}/tperf/",
         f"{require_host()}:{remote_src}/tperf/"],
        check=True,
    )  # fmt: skip
    ssh(f"echo {shlex.quote(version)} >{shlex.quote(remote_src)}/tperf/harness/VERSION")
    return version


def remote_module(python: str, module: str, pythonpath: str) -> list[str]:
    """`env PYTHONPATH=<pythonpath> <python> -m tperf.<module>`: a host-side module of a pushed package.

    pythonpath starts with the directory the package was pushed to (push_package), then e.g. a transformers src/.
    """
    return ["env", f"PYTHONPATH={pythonpath}", python, "-m", f"tperf.{module}"]


def run_module(module: str, *args: object, **kwargs) -> subprocess.CompletedProcess:
    """Run `python -m tperf.<module> args...` locally, with this package importable whatever the install."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PKG_SRC), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-m", f"tperf.{module}", *map(str, args)], env=env, **kwargs)


@functools.cache
def host_cpus() -> tuple[list[tuple[int, int, int]], frozenset[int]]:
    """The host's (cpu, core, node) rows from lscpu, and the CPUs a process there may run on: all of them on a VM,
    the container's cpuset in a pod."""
    out = ssh_out("lscpu -p=CPU,CORE,NODE && echo -- && python3 -c 'import os; print(*os.sched_getaffinity(0))'")
    rows, _, allowed = out.partition("--")
    table = [tuple(int(x or 0) for x in line.split(",")[:3]) for line in rows.splitlines() if line[:1].isdigit()]
    return table, frozenset(int(c) for c in allowed.split())


def numa_nodes() -> list[int]:
    """The host's NUMA nodes that hold CPUs this process may use."""
    rows, allowed = host_cpus()
    return sorted({n for cpu, _, n in rows if cpu in allowed})


def pick_cpus(rows: Sequence[tuple[int, int, int]], allowed: frozenset[int], node: int, count: int) -> list[int]:
    """First allowed hardware thread of `count` cores on `node`. The node's first core is housekeeping (IRQs): it is
    skipped when it is ours to use (a VM), and already left out of the cpuset when it is not (a pod)."""
    on_node = [(cpu, core) for cpu, core, n in rows if n == node]
    skip = on_node[0][1] if on_node and on_node[0][0] in allowed else None
    seen, cpus = set(), []
    for cpu, core in on_node:
        if cpu in allowed and core != skip and core not in seen:
            seen.add(core)
            cpus.append(cpu)
    if len(cpus) < count:
        die(
            f"NUMA node {node} has {len(cpus)} usable cores (housekeeping core excluded), {count} needed: lower NCORES"
        )
    return cpus[:count]


def cpus_for(node: int, count: int) -> str:
    """First hardware thread of `count` cores on a NUMA node this host lets us use, skipping housekeeping."""
    rows, allowed = host_cpus()
    return ",".join(map(str, pick_cpus(rows, allowed, node, count)))


def numactl(cpus: str, node: int | str) -> list[str]:
    """`numactl` pinning to `cpus`, and to `node`'s memory when the host has several nodes. On one node --membind
    changes nothing, and a pod's seccomp profile refuses it (set_mempolicy: Operation not permitted)."""
    return ["numactl", f"--physcpubind={cpus}", *([f"--membind={node}"] if len(numa_nodes()) > 1 else [])]


@functools.cache
def gpu_count() -> int:
    return len(ssh_out(["nvidia-smi", "-L"]).splitlines())


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def daily_lock_free() -> bool:
    """False while the daily run (or another GPU run) holds the lock."""
    return ssh(["flock", "-n", DAILY_LOCK, "true"], check=False).returncode == 0


def locked(args: Sequence[object]) -> list[object]:
    """Wrap a remote command so it runs under the daily lock, failing at once if the lock is taken."""
    return ["flock", "-n", "-E", "75", DAILY_LOCK, *args]


def harness_version() -> str:
    from tperf.common.harness import version

    return version()


def download_model(model: str) -> None:
    """Pre-download a model on the host (not timed)."""
    ssh([*env_args(HF_ENV), HF_CLI, "download", model], stdout=subprocess.DEVNULL)


class Worktree:
    """A detached worktree of the host's transformers clone, removed on exit."""

    def __init__(self, path: str, rev: str):
        self.path, self.rev = path, rev

    def __enter__(self) -> "Worktree":
        ssh(["git", "-C", TF, "worktree", "add", "-q", "--detach", self.path, self.rev])
        return self

    def __exit__(self, *exc) -> None:
        ssh(f"git -C {TF} worktree remove --force {self.path}; git -C {TF} worktree prune", check=False)


def fetch_main(ref: str = "refs/daily/main", rev: str | None = None) -> str:
    """Fetch transformers main into `ref` on the host; return the SHA of `rev` (default: that main)."""
    ssh(["git", "-C", TF, "fetch", "-q", REPO_URL, f"+main:{ref}"])
    return ssh_out(["git", "-C", TF, "rev-parse", rev or ref])
