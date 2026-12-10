"""Summarize `tperf rustlib run` results: per scenario, the median load/encode time over the runs, the Rust library's
throughput (tokens/s for tokenize, MB/s for safetensors), and how much the runs differ.

Usage: tperf rustlib summarize results/<timestamp>-rustlib
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_rows(results_dir: Path) -> list[dict]:
    rows = []
    for f in sorted(Path(results_dir).rglob("rustlib.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def summarize(rows: list[dict]) -> str:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)
    lines = [f"{'scenario':<42} {'median':>10}  {'throughput':>16}  {'CoV runs':>8}  runs"]
    for name, rs in by.items():
        ok = [r for r in rs if r.get("success")]
        if not ok:
            lines.append(f"{name:<42} FAILED: {rs[0].get('error', '')[:70]}")
            continue
        medians_ms = [r["median_s"] * 1e3 for r in ok]
        med = statistics.median(medians_ms)
        cov = 100 * statistics.stdev(medians_ms) / statistics.fmean(medians_ms) if len(medians_ms) > 1 else 0.0
        if ok[0]["bench"] == "tokenize":
            thr = statistics.median([r["tokens_per_s"] for r in ok if r.get("tokens_per_s")] or [0])
            throughput = f"{thr:,.0f} tok/s"
        else:
            thr = statistics.median([r["mb_per_s"] for r in ok if r.get("mb_per_s")] or [0])
            throughput = f"{thr:,.0f} MB/s"
        flag = " *" if cov > 2 else ""
        lines.append(f"{name:<42} {med:>8.3f}ms  {throughput:>16}  {cov:>7.1f}%{flag}  {len(ok)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", type=Path)
    a = p.parse_args(argv)
    print(summarize(load_rows(a.results_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
