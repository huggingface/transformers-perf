"""tperf rustlib run: microbenchmark the Rust libraries under transformers (tokenizers, safetensors), locally.

CPU and disk only — no bench host. Each scenario is measured `runs` times; results land in results/<timestamp>-<label>/
rustlib.jsonl and a summary is printed. These isolated numbers feed the combined report (`tperf rustlib report`).

Usage: tperf rustlib run [runs=3] [label=rustlib]
  SCENARIOS=scenarios/rustlib.jsonl   --warmup 3 --reps 20   --drop-caches (cold safetensors load; needs root on Linux)
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from tperf.common.benchlib import ROOT, log, stamp
from tperf.rustlib import bench
from tperf.rustlib.summarize import summarize


def scenario_name(spec: dict) -> str:
    if spec.get("name"):
        return spec["name"]
    if spec["bench"] == "tokenize":
        tok = (spec.get("tokenizer") or "tok").split("/")[-1]
        return f"tok-{tok}-b{spec.get('batch_size', 1)}-s{spec.get('seq_len', 128)}-{spec.get('mode', 'batch')}"
    size = spec.get("synth_mb") or (Path(spec["path"]).name if spec.get("path") else "?")
    return f"st-{size}mb-{spec.get('loader', 'torch')}"


def drop_caches() -> bool:
    """Evict the page cache so the next safetensors load reads from storage. Linux + root only; returns whether it ran."""
    try:
        os.sync()
        Path("/proc/sys/vm/drop_caches").write_text("1\n")
        return True
    except OSError:
        return False


def run_scenario(spec: dict, synth_dir: Path, tok_cache: dict, a: argparse.Namespace) -> dict:
    kind = spec["bench"]
    if kind == "tokenize":
        key = spec["tokenizer"]
        if key not in tok_cache:
            tok_cache[key] = bench.load_tokenizer(key)
        return bench.bench_tokenize(
            tok_cache[key], spec.get("batch_size", 1), spec.get("seq_len", 128), spec.get("mode", "batch"),
            a.warmup, a.reps,
        )  # fmt: skip
    if kind == "safetensors":
        path = Path(spec["path"]) if spec.get("path") else synth_dir / f"{spec['name']}.safetensors"
        if not path.exists():
            bench.synth_file(path, spec.get("synth_mb", 256), spec.get("dtype", "float32"))
        cold = drop_caches() if a.drop_caches else False
        result = bench.bench_safetensors(path, spec.get("loader", "torch"), 0 if cold else a.warmup, a.reps)
        result["cache"] = "cold" if cold else "warm"
        return result
    raise ValueError(f"unknown bench {kind!r} (tokenize|safetensors)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="?", type=int, default=3)
    p.add_argument("label", nargs="?", default="rustlib")
    p.add_argument("--scenarios", default=os.environ.get("SCENARIOS") or "scenarios/rustlib.jsonl")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--drop-caches", action="store_true", help="cold safetensors load (Linux + root)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    scen_path = Path(a.scenarios) if os.path.isabs(a.scenarios) else ROOT / a.scenarios
    scenarios = [
        json.loads(line) for line in scen_path.read_text().splitlines() if line.strip() and not line.startswith("#")
    ]
    for spec in scenarios:
        spec["name"] = scenario_name(spec)

    out = a.out or ROOT / "results" / f"{stamp()}-{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    synth_dir = out / "synth"
    synth_dir.mkdir(exist_ok=True)
    log(f"Results: {out}")

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tok_cache: dict = {}
    rows = []
    for run in range(1, a.runs + 1):
        for spec in scenarios:
            base = {"name": spec["name"], "run": run, "started_at": started_at}
            try:
                row = {**base, "success": True, **run_scenario(spec, synth_dir, tok_cache, a)}
            except Exception as e:  # one scenario failing does not stop the rest
                row = {**base, "success": False, "error": repr(e)}
                log(f"  {spec['name']} run {run} FAILED: {e!r}")
            rows.append(row)

    (out / "rustlib.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for f in synth_dir.glob("*.safetensors"):  # synthesized files can be large
        f.unlink()
    summary = summarize(rows)
    print(summary)
    (out / "summary.txt").write_text(summary + "\n")
    return 0 if all(r["success"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
