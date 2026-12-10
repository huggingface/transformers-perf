"""Hermetic tests for the rustlib microbenchmarks and the combined report: a tokenizer trained on the fly and a
synthesized safetensors file, so nothing is downloaded."""

import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from tperf.rustlib import bench, report
from tperf.rustlib.summarize import summarize


def tiny_tokenizer():
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([bench.DEFAULT_TEXT], trainers.WordLevelTrainer(special_tokens=["[UNK]"]))
    return tok


def test_make_documents_shape():
    docs = bench.make_documents(bench.DEFAULT_TEXT, batch_size=4, seq_len=20)
    assert len(docs) == 4
    assert all(len(d.split()) == 20 for d in docs)
    assert len(set(docs)) > 1  # not identical, so no cache flatters the numbers


def test_bench_tokenize_single_and_batch():
    tok = tiny_tokenizer()
    for mode in ("single", "batch"):
        r = bench.bench_tokenize(tok, batch_size=8, seq_len=32, mode=mode, warmup=1, reps=3)
        assert r["bench"] == "tokenize" and r["mode"] == mode
        assert r["tokens"] > 0 and r["tokens_per_s"] > 0
        assert r["reps"] == 3 and r["median_s"] > 0
        assert r["tokenizers_version"]  # version is recorded


def test_bench_tokenize_rejects_unknown_mode():
    with pytest.raises(ValueError):
        bench.bench_tokenize(tiny_tokenizer(), 1, 8, "nope", 0, 1)


def test_bench_safetensors_roundtrip(tmp_path):
    path = bench.synth_file(tmp_path / "m.safetensors", size_mb=4, dtype="float32")
    assert path.stat().st_size >= 4 * 1024 * 1024 * 0.5
    for loader in ("torch", "safe_open"):
        r = bench.bench_safetensors(path, loader, warmup=1, reps=3)
        assert r["bench"] == "safetensors" and r["loader"] == loader
        assert r["size_mb"] > 0 and r["mb_per_s"] > 0
        assert r["safetensors_version"]


def test_summarize_groups_and_flags_failures():
    rows = [
        {"name": "tok-a", "run": 1, "success": True, "bench": "tokenize", "median_s": 0.001, "tokens_per_s": 1000.0},
        {"name": "tok-a", "run": 2, "success": True, "bench": "tokenize", "median_s": 0.001, "tokens_per_s": 1000.0},
        {"name": "st-b", "run": 1, "success": False, "error": "boom"},
    ]
    out = summarize(rows)
    assert "tok-a" in out and "1,000 tok/s" in out
    assert "st-b" in out and "FAILED" in out


# --- report (#5) --------------------------------------------------------------


def write_harness_result(run_dir, scenario, load_s, tokenize_s, e2e):
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        scenario: {
            "config": {"name": scenario},
            "measurements": {"startup": {"load_time": load_s, "tokenize_time": tokenize_s}, "e2e_latency": e2e},
        }
    }
    (run_dir / "x_benchmark_0.json").write_text(json.dumps(payload))


def test_layers_from_results(tmp_path):
    write_harness_result(tmp_path, "llama-eager", load_s=2.0, tokenize_s=0.01, e2e=[0.4, 0.5, 0.6])
    (tmp_path / "manifest.json").write_text(
        json.dumps({"tokenizers_version": "0.23.3", "safetensors_version": "0.8.0"})
    )
    layers = report.layers_from_results(tmp_path)
    assert len(layers) == 1
    ly = layers[0]
    assert ly["scenario"] == "llama-eager"
    assert ly["load_ms"] == 2000.0 and ly["tokenize_ms"] == 10.0 and ly["generate_ms"] == 500.0  # median of e2e
    versions = report.versions_from_manifest(tmp_path)
    assert versions["tokenizers_version"] == "0.23.3" and versions["safetensors_version"] == "0.8.0"


def test_native_breakdown_sums_rust_areas(tmp_path):
    # folded stacks: innermost frame decides the area; one sample in each Rust .so and one in torch
    folded = tmp_path / "p.folded"
    folded.write_text(
        "python3;encode (/v/site-packages/tokenizers/tokenizers.abi3.so) 40\n"
        "python3;deserialize (/v/site-packages/safetensors/_safetensors_rust.abi3.so) 20\n"
        "python3;at::native (/v/torch/lib/libtorch_cpu.so) 40\n"
    )
    nb = report.native_breakdown(folded, rate=100)
    assert nb["total_s"] == pytest.approx(1.0)  # 100 samples / 100 Hz
    assert nb["areas"]["tokenizers (Rust)"] == pytest.approx(0.4)
    assert nb["areas"]["safetensors (Rust)"] == pytest.approx(0.2)
    assert nb["rust_s"] == pytest.approx(0.6) and nb["rust_pct"] == pytest.approx(60.0)


def test_render_html_includes_stages_and_rust(tmp_path):
    write_harness_result(tmp_path, "llama-eager", 2.0, 0.01, [0.5])
    layers = report.layers_from_results(tmp_path)
    native = {
        "by_area": {"tokenizers (Rust)": 0.4, "torch": 0.4},
        "total_s": 0.8,
        "rust_s": 0.4,
        "rust_pct": 50.0,
        "areas": {"tokenizers (Rust)": 0.4, "safetensors (Rust)": 0.0},
    }
    html = report.render_html(layers, {"tokenizers_version": "0.23.3"}, native, [])
    assert "safetensors" in html and "tokenizers" in html
    assert "llama-eager" in html and "50.0%" in html
    assert "⚙ Rust" in html  # Rust stages badged


def test_report_main_writes_html(tmp_path):
    write_harness_result(tmp_path, "s1", 1.0, 0.02, [0.3, 0.4])
    out = tmp_path / "report.html"
    rc = report.main(["--results", str(tmp_path), "--out", str(out)])
    assert rc == 0 and out.exists() and "Where time goes" in out.read_text()
