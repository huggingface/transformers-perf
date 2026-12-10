"""Daily/publish/dashboard wiring for the rustlib suite: row flattening (record) and the daily series (dashboard),
plus a dashboard build smoke with rustlib rows. No host, no dataset."""

import argparse
import json

from tperf.common.record import RUSTLIB_COLUMNS, rustlib_rows
from tperf.dashboard.build import RUSTLIB_METRICS, build, rustlib_series


def write_jsonl(run_dir, rows):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rustlib.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_rustlib_rows_flatten(tmp_path):
    write_jsonl(
        tmp_path / "rustlib",
        [
            {
                "name": "tok-a",
                "run": 1,
                "started_at": "2026-12-10T00:00:00+00:00",
                "success": True,
                "bench": "tokenize",
                "mode": "batch",
                "batch_size": 32,
                "seq_len": 128,
                "tokens": 4096,
                "tokens_per_s": 5e6,
                "median_s": 0.002,
                "min_s": 0.0019,
                "max_s": 0.0021,
                "cov_pct": 1.0,
                "tokenizers_version": "0.23.3",
            },
            {
                "name": "st-b",
                "run": 1,
                "started_at": "2026-12-10T00:00:00+00:00",
                "success": False,
                "error": "boom",
                "bench": "safetensors",
            },
        ],
    )
    a = argparse.Namespace(group="20261210-000000-daily-rustlib", label="daily-rustlib", cpus="1-8")
    env = {"source": "main", "commit_id": "abc", "branch": "main"}
    rows = rustlib_rows(tmp_path / "rustlib", a, env)
    assert len(rows) == 2
    ok = rows[0]
    assert ok["name"] == "tok-a" and ok["bench"] == "tokenize" and ok["source"] == "main"
    assert ok["run_id"] == "20261210-000000-daily-rustlib-run1"
    assert ok["median_ms"] == 2.0 and ok["tokens_per_s"] == 5e6
    assert rows[1]["success"] is False and rows[1].get("median_ms") is None
    # every produced key is a known column (the parquet schema is keyed on RUSTLIB_COLUMNS)
    assert set(rows[0]) <= set(RUSTLIB_COLUMNS)


def _published_rows():
    base = {"label": "daily-rustlib", "source": "main", "commit_id": "c1", "commit_subject": "s", "cpu_model": "Xeon"}
    rows = []
    for day, gid in enumerate(("g1", "g2")):
        for run in (1, 2):
            rows.append(
                {
                    **base,
                    "group_id": gid,
                    "started_at": f"2026-12-0{day + 1}T00:00:00+00:00",
                    "run": run,
                    "name": "tok-llama-b32-s128-batch",
                    "bench": "tokenize",
                    "tokenizer": "meta-llama/Llama-2-7b-hf",
                    "batch_size": 32,
                    "seq_len": 128,
                    "mode": "batch",
                    "tokens_per_s": 5.0e6 + run,
                    "tokenizers_version": "0.23.3",
                    "success": True,
                }
            )
            rows.append(
                {
                    **base,
                    "group_id": gid,
                    "started_at": f"2026-12-0{day + 1}T00:00:00+00:00",
                    "run": run,
                    "name": "st-512mb-torch",
                    "bench": "safetensors",
                    "size_mb": 512.0,
                    "loader": "torch",
                    "cache": "warm",
                    "mb_per_s": 25000.0 + run,
                    "safetensors_version": "0.8.0",
                    "success": True,
                }
            )
    return rows


def test_rustlib_series_picks_metric_per_bench():
    series = rustlib_series(_published_rows())
    by_model = {s["model"]: s for s in series}
    assert by_model["tokenizers"]["metric"] == "tok_s"
    assert by_model["safetensors"]["metric"] == "mb_s"
    tok = by_model["tokenizers"]
    assert tok["group"] == "Rust libraries (tokenizers, safetensors)" and tok["suite"] == "rustlib"
    assert len(tok["points"]) == 2  # two daily groups
    assert tok["points"][0]["values"]["tok_s"][0] > 0  # median of the runs


def test_rustlib_series_ignores_non_daily():
    rows = [{**r, "label": "manual"} for r in _published_rows()]
    assert rustlib_series(rows) == []


def test_build_includes_rustlib_on_main_page():
    pages = build([], rust_rows=_published_rows())
    main = pages["main.html"]
    assert any(s["suite"] == "rustlib" for s in main["series"])
    assert "tok_s" in main["series_metrics"] and "mb_s" in main["series_metrics"]
    assert set(RUSTLIB_METRICS) <= set(main["series_metrics"])
