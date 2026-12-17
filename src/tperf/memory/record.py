"""One memory pass recorded inside the current process, around code tperf.memory.profile does not run itself.

    python -m tperf.memory.record --record gpu|host --out <dir> -m <module> [args...]

Runs `python -m <module> [args...]` with one recorder on, for the whole process:
- gpu: the CUDA caching allocator's history -> gpu_summary.json, gpu_snapshot.pickle.gz (pytorch.org/memory_viz)
- host: memray, native stacks included -> host.memray.bin
the files tperf.memory.report reads. One recorder per process, as in tperf.memory.profile: memray would count the GPU
trace's host memory as the program's, and slow its allocations down.

The `transformers serve` server records the same way from the environment (tperf.serve.entry, set by
`tperf.serve.bench --record`): TPERF_RECORD=gpu|host and TPERF_RECORD_DIR=<dir>. These programs mark no phases, so
the GPU timeline has no phase boundaries.
"""

import argparse
import contextlib
import json
import runpy
import sys
from collections.abc import Iterator
from pathlib import Path


ENV_RECORD = "TPERF_RECORD"
ENV_DIR = "TPERF_RECORD_DIR"
KINDS = ("gpu", "host")
MAX_ENTRIES = 2_000_000  # GPU trace ring buffer (events), as tperf.memory.profile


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
