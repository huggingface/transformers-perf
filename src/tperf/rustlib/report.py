"""tperf rustlib report: one view of where a run's time goes, Rust layers included.

Stitches, per scenario of a harness results directory, the stages that actually run in order — model load (safetensors,
Rust), tokenize (tokenizers, Rust), and generation (Python / torch / CUDA) — into one stacked timeline, so the Rust
libraries sit next to the forward instead of outside the picture. With a py-spy `--native` profile it also shows where
the wall time went by area of code, with the two Rust areas broken out and summed as a share of the whole. With a
`tperf rustlib run` results directory it adds the isolated Rust throughput (tokens/s, MB/s) as a reference.

    tperf rustlib report --results results/<ts>-run1 --profile results/<ts>-memory/profile/python.folded \
        --rustlib results/<ts>-rustlib --out report.html

--results is the only required input; --profile and --rustlib enrich the view when present.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

# Stage -> (label, whether it is a Rust library, colour). The order is the order they run.
STAGES = (
    ("load_ms", "Model load — safetensors", True, "#e8793a"),
    ("tokenize_ms", "Tokenize — tokenizers", True, "#8b5cf6"),
    ("generate_ms", "Generation — torch / CUDA", False, "#3b82f6"),
)
RUST_AREAS = ("tokenizers (Rust)", "safetensors (Rust)")


def layers_from_results(run_dir: Path) -> list[dict]:
    """Per scenario: the wall time of each stage, in ms. Load and tokenize are single startup timings; generation is the
    median of the measured iterations."""
    out = []
    for f in sorted(Path(run_dir).rglob("*_benchmark_*.json")):
        for entry in json.loads(f.read_text()).values():
            startup = entry.get("measurements", {}).get("startup") or {}
            e2e = entry.get("measurements", {}).get("e2e_latency") or []
            out.append({
                "scenario": entry["config"]["name"],
                "load_ms": (startup.get("load_time") or 0.0) * 1e3,
                "tokenize_ms": (startup.get("tokenize_time") or 0.0) * 1e3,
                "generate_ms": statistics.median(e2e) * 1e3 if e2e else 0.0,
            })  # fmt: skip
    return out


def versions_from_manifest(run_dir: Path) -> dict:
    manifest = Path(run_dir) / "manifest.json"
    if not manifest.exists():
        return {}
    m = json.loads(manifest.read_text())
    keys = ("transformers_version", "torch_version", "tokenizers_version", "safetensors_version")
    return {k: m.get(k, "") for k in keys}


def native_breakdown(folded: Path, rate: int) -> dict:
    """Seconds by area of code from a py-spy profile, with the Rust areas summed. Needs a `--native` profile for the
    Rust `.so` frames to appear; otherwise their share reads as zero."""
    from tperf.common import pystacks

    summary = pystacks.summarize(pystacks.parse_raw(Path(folded).read_text()), rate)
    by_area = summary["groups"][0]["by_area"] if summary["groups"] else {}
    total = summary["seconds"] or 0.0
    rust_s = sum(by_area.get(a, 0.0) for a in RUST_AREAS)
    return {
        "by_area": by_area,
        "total_s": total,
        "rust_s": rust_s,
        "rust_pct": 100 * rust_s / total if total else 0.0,
        "areas": {a: by_area.get(a, 0.0) for a in RUST_AREAS},
    }


def rustlib_reference(rustlib_dir: Path) -> list[dict]:
    """The isolated Rust microbench rows, summarized per scenario (name, bench, median ms, throughput)."""
    from tperf.rustlib.summarize import load_rows

    rows = load_rows(rustlib_dir)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    out = []
    for name, rs in by.items():
        ok = [r for r in rs if r.get("success")]
        if not ok:
            continue
        median_ms = statistics.median([r["median_s"] * 1e3 for r in ok])
        if ok[0]["bench"] == "tokenize":
            thr = statistics.median([r["tokens_per_s"] for r in ok if r.get("tokens_per_s")] or [0])
            out.append({"name": name, "bench": "tokenize", "median_ms": median_ms, "throughput": f"{thr:,.0f} tok/s"})
        else:
            thr = statistics.median([r["mb_per_s"] for r in ok if r.get("mb_per_s")] or [0])
            out.append(
                {"name": name, "bench": "safetensors", "median_ms": median_ms, "throughput": f"{thr:,.0f} MB/s"}
            )
    return out


def _bar(layers: dict, scale: float) -> str:
    """One stacked timeline for a scenario, widths proportional to the longest scenario's total."""
    total = sum(layers[k] for k, *_ in STAGES)
    segments = []
    for key, label, is_rust, colour in STAGES:
        ms = layers[key]
        if ms <= 0:
            continue
        pct = 100 * ms / scale if scale else 0.0
        badge = " ⚙ Rust" if is_rust else ""
        segments.append(
            f'<div class="seg" style="width:{pct:.3f}%;background:{colour}" '
            f'title="{label}{badge}: {ms:.1f} ms"><span>{ms:.0f}ms</span></div>'
        )
    return (
        f'<tr><td class="name">{layers["scenario"]}</td>'
        f'<td class="bar"><div class="track">{"".join(segments)}</div></td>'
        f'<td class="total">{total:.0f} ms</td></tr>'
    )


def render_html(layers: list[dict], versions: dict, native: dict | None, rustlib: list[dict]) -> str:
    scale = max((sum(ly[k] for k, *_ in STAGES) for ly in layers), default=1.0) or 1.0
    legend = "".join(
        f'<span class="key"><i style="background:{c}"></i>{lab}{" ⚙ Rust" if rust else ""}</span>'
        for _, lab, rust, c in STAGES
    )
    bars = "".join(_bar(ly, scale) for ly in layers)

    ver = " · ".join(f"{k.replace('_version', '')} {v}" for k, v in versions.items() if v) or "—"

    native_html = ""
    if native:
        rows = "".join(
            f"<tr><td>{a}</td><td>{s:.2f} s</td><td>{100 * s / native['total_s'] if native['total_s'] else 0:.1f}%</td></tr>"
            for a, s in sorted(native["by_area"].items(), key=lambda kv: -kv[1])
        )
        native_html = f"""
        <h2>Where the wall time went <span class="sub">py-spy, {native["total_s"]:.1f} s sampled</span></h2>
        <p class="rust">Rust libraries: <b>{native["rust_s"]:.2f} s ({native["rust_pct"]:.1f}%)</b>
           — tokenizers {native["areas"].get("tokenizers (Rust)", 0):.2f} s,
           safetensors {native["areas"].get("safetensors (Rust)", 0):.2f} s.
           <span class="sub">(zero unless the profile was recorded with --native)</span></p>
        <table class="areas"><tr><th>area</th><th>self time</th><th>share</th></tr>{rows}</table>"""

    rustlib_html = ""
    if rustlib:
        rows = "".join(
            f"<tr><td>{r['name']}</td><td>{r['bench']}</td><td>{r['median_ms']:.3f} ms</td><td>{r['throughput']}</td></tr>"
            for r in rustlib
        )
        rustlib_html = f"""
        <h2>Isolated Rust throughput <span class="sub">tperf rustlib run</span></h2>
        <table class="areas"><tr><th>scenario</th><th>bench</th><th>median</th><th>throughput</th></tr>{rows}</table>"""

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>tperf — where time goes</title>
<style>
 body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;color:#1b1f23;max-width:1000px}}
 h1{{font-size:1.4rem;margin:0 0 .2rem}} h2{{font-size:1.05rem;margin:2rem 0 .6rem}}
 .sub{{color:#6a737d;font-weight:400;font-size:.85em}}
 .meta{{color:#6a737d;margin-bottom:1rem}}
 .legend{{margin:.5rem 0 1rem}} .key{{margin-right:1.2rem;white-space:nowrap}}
 .key i{{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:.3rem;vertical-align:-1px}}
 table{{border-collapse:collapse;width:100%}} td,th{{padding:.3rem .5rem;text-align:left}}
 .timeline td{{border-bottom:1px solid #eee;vertical-align:middle}}
 .name{{width:36%;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.82rem}}
 .total{{width:5rem;text-align:right;color:#6a737d}}
 .track{{display:flex;height:22px;background:#f2f3f5;border-radius:3px;overflow:hidden}}
 .seg{{display:flex;align-items:center;justify-content:center;color:#fff;font-size:.7rem;min-width:2px;overflow:hidden}}
 .seg span{{padding:0 2px;text-shadow:0 1px 1px rgba(0,0,0,.25)}}
 .areas th{{border-bottom:2px solid #ddd}} .areas td{{border-bottom:1px solid #f0f0f0}}
 .rust{{background:#fff7ed;border:1px solid #fed7aa;border-radius:4px;padding:.5rem .7rem}}
</style></head><body>
<h1>Where time goes — load, tokenize, generate</h1>
<div class="meta">{ver}</div>
<div class="legend">{legend}</div>
<table class="timeline">{bars}</table>
{native_html}
{rustlib_html}
<p class="sub">Load and tokenize are one-off startup timings (outside the measured generation window); generation is the
median of the measured iterations. Rust stages are the safetensors deserialize and the tokenizers encode.</p>
</body></html>"""


def render_text(layers: list[dict], versions: dict, native: dict | None) -> str:
    lines = [f"{'scenario':<44} {'load':>8} {'tokenize':>9} {'generate':>9} {'total':>9}"]
    for ly in layers:
        total = sum(ly[k] for k, *_ in STAGES)
        lines.append(
            f"{ly['scenario']:<44} {ly['load_ms']:>7.0f}m {ly['tokenize_ms']:>8.1f}m "
            f"{ly['generate_ms']:>8.0f}m {total:>8.0f}m"
        )
    if native:
        lines.append(
            f"\nRust (py-spy): {native['rust_s']:.2f}s / {native['total_s']:.1f}s = {native['rust_pct']:.1f}%  "
            f"(tokenizers {native['areas'].get('tokenizers (Rust)', 0):.2f}s, "
            f"safetensors {native['areas'].get('safetensors (Rust)', 0):.2f}s)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--results", type=Path, required=True, help="a harness results directory (manifest + *_benchmark_*.json)"
    )
    p.add_argument("--profile", type=Path, default=None, help="a py-spy folded profile (use --native for Rust frames)")
    p.add_argument("--profile-rate", type=int, default=200, help="the rate the profile was recorded at")
    p.add_argument("--rustlib", type=Path, default=None, help="a `tperf rustlib run` results directory")
    p.add_argument(
        "--out", type=Path, default=None, help="write report.html here (default: <results>/rustlib-report.html)"
    )
    a = p.parse_args(argv)

    layers = layers_from_results(a.results)
    if not layers:
        print(f"no harness results (*_benchmark_*.json) under {a.results}", file=sys.stderr)
        return 1
    versions = versions_from_manifest(a.results)
    native = native_breakdown(a.profile, a.profile_rate) if a.profile else None
    rustlib = rustlib_reference(a.rustlib) if a.rustlib else []

    out = a.out or a.results / "rustlib-report.html"
    out.write_text(render_html(layers, versions, native, rustlib))
    print(render_text(layers, versions, native))
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
