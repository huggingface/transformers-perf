"""One memory pass recorded inside the current process, around code tperf.memory.profile does not run itself.

    python -m tperf.memory.record --record gpu|host --out <dir> -m <module> [args...]

Runs `python -m <module> [args...]` with one recorder on, for the whole process:
- gpu: the CUDA caching allocator's history -> gpu_summary.json, gpu_snapshot.pickle.gz (pytorch.org/memory_viz)
- host: memray, native stacks included -> host.memray.bin
the files tperf.memory.report reads. One recorder per process, as in tperf.memory.profile: memray would count the GPU
trace's host memory as the program's, and slow its allocations down.

The `transformers serve` server records from the environment instead (tperf.serve.entry, set by
`tperf.serve.bench --record`): TPERF_RECORD=gpu|host and TPERF_RECORD_DIR=<dir>, in the process that runs the model.
That is a child the server spawns, which never runs its own cleanup: it ignores Ctrl+C and leaves through os._exit
when the server does. So it records with `start_watched`, which writes the files when the benchmark asks for them
(`finish_watched`, before it stops the server), not at exit. These programs mark no phases, so the GPU timeline has
no phase boundaries.
"""

import argparse
import contextlib
import json
import os
import runpy
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path


ENV_RECORD = "TPERF_RECORD"
ENV_DIR = "TPERF_RECORD_DIR"
KINDS = ("gpu", "host")
MAX_ENTRIES = 2_000_000  # GPU trace ring buffer (events), as tperf.memory.profile
# start_watched / finish_watched handshake, files in the recording's directory
STARTED, STOP, DONE, FAILED = "record.started", "record.stop", "record.done", "record.error"
POLL_S = 0.5


@contextlib.contextmanager
def recording(kind: str, out: Path | str) -> Iterator[None]:
    """Record `kind` around the block, then write its files into `out` (also when the block raises or exits)."""
    if kind not in KINDS:
        raise ValueError(f"unknown recording {kind!r}: {' or '.join(KINDS)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if kind == "host":
        import memray

        path = out / "host.memray.bin"
        path.unlink(missing_ok=True)
        with memray.Tracker(path, native_traces=True, file_format=memray.FileFormat.AGGREGATED_ALLOCATIONS):
            yield
        return
    import torch

    if not torch.cuda.is_available():
        yield
        return
    torch.cuda.memory._record_memory_history(max_entries=MAX_ENTRIES, stacks="python")
    try:
        yield
    finally:
        write_gpu(out)


def start_watched(kind: str, out: Path | str, process: str = "") -> None:
    """Start recording `kind` in this process, and write its files into `out` once `finish_watched` asks (it creates
    `out/record.stop`; a thread here waits for it), then create `out/record.done`. For a process that leaves without
    running its cleanup, so a `with recording(...)` around its work would never write anything."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (STOP, DONE, FAILED):
        (out / name).unlink(missing_ok=True)
    context = recording(kind, out)
    context.__enter__()
    (out / STARTED).write_text(json.dumps({"kind": kind, "pid": os.getpid(), "process": process}))

    def write_when_asked() -> None:
        while not (out / STOP).exists():
            time.sleep(POLL_S)
        try:
            context.__exit__(None, None, None)
        except BaseException as e:  # noqa: BLE001 (reported to the benchmark, which carries on)
            (out / FAILED).write_text(f"{type(e).__name__}: {e}")
        finally:
            (out / DONE).touch()

    threading.Thread(target=write_when_asked, name="tperf-record", daemon=True).start()


def finish_watched(out: Path | str, timeout: float = 900, alive: Callable[[], bool] | None = None) -> dict:
    """Ask the process `start_watched` runs in to write its files, and wait for them. Returns what it said when it
    started ({kind, pid, process}) and `write_s`, with `error` when nothing started recording, the process exited
    first (or `alive()` turned false), writing failed or took longer than `timeout` seconds."""
    out = Path(out)
    if not (out / STARTED).is_file():
        return {"error": "no process started recording"}
    info = json.loads((out / STARTED).read_text())
    (out / STOP).touch()
    t0 = time.monotonic()
    while not (out / DONE).exists():
        if time.monotonic() - t0 > timeout:
            info["error"] = f"the recording was not written within {timeout:.0f} s"
            break
        if not _pid_alive(info["pid"]) or (alive is not None and not alive()):
            info["error"] = "the recording process exited before writing its files"
            break
        time.sleep(POLL_S)
    info["write_s"] = round(time.monotonic() - t0, 1)
    if (out / FAILED).is_file():
        info["error"] = (out / FAILED).read_text()
    return info


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def write_gpu(out: Path) -> None:
    import gzip
    import pickle

    import torch

    from tperf.memory.profile import MARKER_FUNCTION, MARKER_UNIT
    from tperf.memory.report import gpu_summary, strip_hidden_frames

    snapshot = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    summary = gpu_summary(snapshot, MARKER_FUNCTION, MARKER_UNIT)
    (out / "gpu_summary.json").write_text(json.dumps(summary, separators=(",", ":")))
    with gzip.open(out / "gpu_snapshot.pickle.gz", "wb", compresslevel=6) as f:
        pickle.dump(strip_hidden_frames(snapshot), f)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    # Everything after -m <module> is the module's: split there, so its options never meet this parser
    split = argv.index("-m") if "-m" in argv else len(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", required=True, choices=KINDS)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv[:split])
    if split + 1 >= len(argv):
        p.error("-m <module> [args...] is required")
    module, rest = argv[split + 1], argv[split + 2 :]
    sys.argv = [module, *rest]
    a.module = module
    with recording(a.record, a.out):
        runpy.run_module(a.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
