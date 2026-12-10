"""Microbenchmarks for the Rust libraries under transformers: tokenizers (encode) and safetensors (load).

Runs anywhere — CPU and disk only, no GPU, no bench host. Each config is measured on its own and printed as one JSON
object, so a change lands on the library, not the model forward. `tperf rustlib run` drives a grid of these; the numbers
also feed the combined per-layer report (`tperf rustlib report`), as the isolated Rust reference.

    python -m tperf.rustlib.bench tokenize --tokenizer bert-base-uncased --batch-size 32 --seq-len 128 --mode batch
    python -m tperf.rustlib.bench safetensors --synth-mb 512 --loader torch

Both benches measure the Rust layer directly: tokenize drives the raw `tokenizers.Tokenizer` under a transformers fast
tokenizer (no Python per-token overhead); safetensors drives `safetensors` deserialize from a real file on disk.
"""

import argparse
import json
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# A passage with enough distinct words to build non-identical documents; the exact token count is measured, not assumed.
DEFAULT_TEXT = (
    "The Storming of the Bastille in Paris on 14 July 1789 led to a series of radical changes across France, as the "
    "old order gave way to new institutions, assemblies, and declarations that reshaped law, taxation, land, and the "
    "relationship between citizens and the state over the following decade of revolution and war in Europe and beyond."
)


def _version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def measure(fn, warmup: int, reps: int) -> list[float]:
    """Seconds per call: `warmup` untimed calls, then `reps` timed ones."""
    for _ in range(max(0, warmup)):
        fn()
    times = []
    for _ in range(max(1, reps)):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def stats(values: list[float]) -> dict:
    """median/mean/min/max (seconds) and coefficient of variation (%), like the GEMM baseline."""
    mean = statistics.fmean(values)
    return {
        "median_s": statistics.median(values),
        "mean_s": mean,
        "min_s": min(values),
        "max_s": max(values),
        "cov_pct": 100 * statistics.stdev(values) / mean if len(values) > 1 and mean else 0.0,
        "reps": len(values),
    }


# --- tokenizers (Rust encode) -------------------------------------------------


def backend_of(tokenizer):
    """The raw `tokenizers.Tokenizer` (Rust) under a transformers fast tokenizer, or the object itself if already one."""
    return getattr(tokenizer, "backend_tokenizer", tokenizer)


def make_documents(text: str, batch_size: int, seq_len: int) -> list[str]:
    """`batch_size` documents of about `seq_len` words each, shifted so they are not identical (a shared string would
    let any cache flatter the numbers)."""
    words = text.split() or ["word"]
    need = max(1, seq_len)
    docs = []
    for i in range(max(1, batch_size)):
        start = (i * 7) % len(words)
        stream = words[start:] + words * (need // len(words) + 2)
        docs.append(" ".join(stream[:need]))
    return docs


def bench_tokenize(
    tokenizer, batch_size: int, seq_len: int, mode: str, warmup: int, reps: int, text: str = DEFAULT_TEXT
) -> dict:
    """Encode `batch_size` documents of ~`seq_len` words. mode "batch": one `encode_batch` (Rust threads the batch);
    "single": a Python loop of `encode` (one thread). Throughput is the measured tokens produced per second."""
    backend = backend_of(tokenizer)
    docs = make_documents(text, batch_size, seq_len)
    if mode == "batch":
        call = lambda: backend.encode_batch(docs)  # noqa: E731
    elif mode == "single":
        call = lambda: [backend.encode(d) for d in docs]  # noqa: E731
    else:
        raise ValueError(f"unknown tokenize mode {mode!r} (single|batch)")
    tokens = sum(len(e.ids) for e in backend.encode_batch(docs))  # one untimed encode for the token count
    s = stats(measure(call, warmup, reps))
    return {
        "bench": "tokenize",
        "mode": mode,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens": tokens,
        "tokens_per_s": tokens / s["median_s"] if s["median_s"] else None,
        "tokenizers_version": _version("tokenizers"),
        **s,
    }


def load_tokenizer(model_id: str):
    """A transformers fast tokenizer (its Rust backend is what bench_tokenize drives)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


# --- safetensors (Rust deserialize) -------------------------------------------


def synth_file(path, size_mb: float, dtype: str = "float32") -> Path:
    """A `.safetensors` file of about `size_mb`, so the bench needs no download. The Rust deserialize path is the same
    for synthetic and real weights."""
    import torch
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch_dtype = getattr(torch, dtype)
    nbytes = int(size_mb * 1024 * 1024)
    elem = torch.empty(0, dtype=torch_dtype).element_size()
    side = max(1, int((nbytes / elem) ** 0.5))
    save_file({"w": torch.zeros(side, side, dtype=torch_dtype)}, str(path))
    return path


def _realize(tensors) -> None:
    """Force the mmap-backed tensors resident — a memcpy of every byte. `load_file`/`get_tensor` return lazy views over
    the mapped file, so without this the bench would time mmap setup, not the read a real weight load pays."""
    for t in tensors:
        t.clone()


def bench_safetensors(path, loader: str, warmup: int, reps: int) -> dict:
    """Load `path` and materialize every tensor (as a real weight load does). loader "torch":
    `safetensors.torch.load_file`; "safe_open": open and fetch each tensor. Throughput is file size / median load time.
    The caller controls cold vs warm cache (`tperf rustlib run --drop-caches`)."""
    path = Path(path)
    size_mb = path.stat().st_size / (1024 * 1024)
    if loader == "torch":
        from safetensors.torch import load_file

        call = lambda: _realize(load_file(str(path), device="cpu").values())  # noqa: E731
    elif loader == "safe_open":
        from safetensors import safe_open

        def call():
            with safe_open(str(path), framework="pt", device="cpu") as f:
                _realize(f.get_tensor(k) for k in f.keys())
    else:
        raise ValueError(f"unknown safetensors loader {loader!r} (torch|safe_open)")
    s = stats(measure(call, warmup, reps))
    return {
        "bench": "safetensors",
        "loader": loader,
        "size_mb": round(size_mb, 2),
        "mb_per_s": size_mb / s["median_s"] if s["median_s"] else None,
        "safetensors_version": _version("safetensors"),
        **s,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="bench", required=True)

    t = sub.add_parser("tokenize", help="tokenizers encode throughput")
    t.add_argument("--tokenizer", required=True, help="a model id with a fast tokenizer")
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--seq-len", type=int, default=128)
    t.add_argument("--mode", choices=["single", "batch"], default="batch")

    s = sub.add_parser("safetensors", help="safetensors load throughput")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--path", help="a .safetensors file to load")
    g.add_argument("--synth-mb", type=float, help="synthesize a file of this size instead")
    s.add_argument("--dtype", default="float32", help="dtype for --synth-mb")
    s.add_argument("--loader", choices=["torch", "safe_open"], default="torch")

    for parser in (t, s):
        parser.add_argument("--warmup", type=int, default=3)
        parser.add_argument("--reps", type=int, default=20)

    a = p.parse_args(argv)
    if a.bench == "tokenize":
        result = bench_tokenize(load_tokenizer(a.tokenizer), a.batch_size, a.seq_len, a.mode, a.warmup, a.reps)
        result["tokenizer"] = a.tokenizer
    else:
        path = a.path or synth_file(Path(tempfile_dir()) / "synth.safetensors", a.synth_mb, a.dtype)
        result = bench_safetensors(path, a.loader, a.warmup, a.reps)
    print(json.dumps(result), flush=True)
    return 0


def tempfile_dir() -> str:
    import tempfile

    return tempfile.mkdtemp(prefix="tperf-rustlib-")


if __name__ == "__main__":
    raise SystemExit(main())
