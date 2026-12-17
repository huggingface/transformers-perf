"""Memory and time profile of the processors benchmark: where its memory and its Python time go, as one report.

    python -m tperf.processors.profile --scenarios scenarios/processors.jsonl --out <dir> [--threads 8] [--commit SHA]

Runs tperf.processors.bench three times, each pass in its own process with one recorder on, as tperf.memory.profile
does for a generation scenario: py-spy sampling it from outside (python pass), memray (host pass, tperf.memory.record)
and the CUDA allocator's history (GPU pass: the encoder stages). One warm-up call and two calls per scenario: nothing
here is timed. Then writes profile.json (kind "processors"), python_summary.json and report.html / time.html
(tperf.memory.report), the directory tperf.memory.publish publishes. A failed pass is reported and leaves its part of
the report empty.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


PASS_ARGS = ["--warmup", "1", "--iterations", "2"]
PYTHON_RATE = 100


def run_passes(a: argparse.Namespace) -> list[str]:
    from tperf.common import pystacks

    errors = []
    bench = ["-m", "tperf.processors.bench", "--scenarios", str(a.scenarios), "--threads", str(a.threads), *PASS_ARGS]
    for name in ("python", "host", "gpu"):
        outputs = ["--output-dir", str(a.out / f"bench-{name}")]
        if name == "python":
            pyspy = pystacks.find_pyspy(sys.executable)
            if pyspy is None:
                errors.append("py-spy is not installed: no python pass")
                continue
            folded = a.out / "python.folded"
            folded.unlink(missing_ok=True)
            command = [*pystacks.record_command(folded, rate=PYTHON_RATE, pyspy=pyspy), sys.executable, *bench]
        else:
            command = [sys.executable, "-m", "tperf.memory.record", "--record", name, "--out", str(a.out), *bench]
        print(f"{name} pass", file=sys.stderr, flush=True)
        rc = subprocess.run([*command, *outputs], check=False).returncode
        if rc:
            errors.append(f"{name} pass exited {rc}")
    return errors


def write_profile(a: argparse.Namespace, errors: list[str]) -> None:
    from tperf.common import pystacks

    scenarios = [json.loads(line) for line in a.scenarios.read_text().splitlines() if line.startswith("{")]
    profile = {"kind": "processors", "commit_id": a.commit, "scenarios": scenarios, "marks": [],
               "error": "; ".join(errors) or None}  # fmt: skip
    (a.out / "profile.json").write_text(json.dumps(profile, indent=1))
    folded = a.out / "python.folded"
    if folded.exists():
        summary = pystacks.summarize(pystacks.parse_raw(folded.read_text()), PYTHON_RATE)
        summary["rate"] = PYTHON_RATE
        summary["processors"] = True
        (a.out / "python_summary.json").write_text(json.dumps(summary, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", type=int, default=1, help="torch intra-op threads, as the timed runs (default 1)")
    p.add_argument("--commit", default=None, help="transformers commit, for the record")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    errors = run_passes(a)
    for error in errors:
        print(f"warning: {error}", file=sys.stderr)
    write_profile(a, errors)
    from tperf.memory.report import build

    print(build(a.out))


if __name__ == "__main__":
    main()
