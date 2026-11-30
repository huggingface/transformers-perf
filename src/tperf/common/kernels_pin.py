"""The `kernels` a transformers checkout accepts, on the bench host: print a directory to put first on PYTHONPATH.

Usage (host side, with the harness venv's python): python -m tperf.common.kernels_pin <transformers checkout>

transformers only loads Hub kernels (flash-attn2, finegrained-fp8, nvfp4, ...) from a `kernels` in
[KERNELS_MIN_VERSION, KERNELS_MAX_VERSION) (src/transformers/utils/import_utils.py), and that range moves: main asked
for 0.19.1-0.20 from 2026-11-28, older commits for 0.18.2-0.19. The venv has one `kernels`, so the side of an A/B whose
checkout wants another one silently loses every Hub kernel: flash_attention_2 falls back to sdpa, FP8 fails.

Prints nothing when the venv's `kernels` is in range (or the checkout names no range); otherwise installs the range's
minimum once into /opt/bench/kernels/<version> (pip --target --no-deps, under a lock: both sides may ask at once) and
prints that directory. Standard library only, apart from pip.
"""

import fcntl
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

CACHE = Path("/opt/bench/kernels")
RANGE = re.compile(r'^KERNELS_(MIN|MAX)_VERSION\s*=\s*"([0-9][0-9.]*)"', re.MULTILINE)


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v)[:3])


def wanted(checkout: Path) -> tuple[str, str] | None:
    """(min, max) from the checkout's import_utils.py, or None when it names no range."""
    try:
        found = dict(RANGE.findall((checkout / "src/transformers/utils/import_utils.py").read_text()))
    except OSError:
        return None
    return (found["MIN"], found["MAX"]) if {"MIN", "MAX"} <= found.keys() else None


def installed() -> str | None:
    try:
        return metadata.version("kernels")
    except metadata.PackageNotFoundError:
        return None


def in_range(version: str | None, lo: str, hi: str) -> bool:
    return version is not None and version_tuple(lo) <= version_tuple(version) < version_tuple(hi)


def pin(checkout: Path, cache: Path = CACHE) -> str:
    """The directory to prepend to PYTHONPATH for this checkout ("" when the venv's kernels will do)."""
    rng = wanted(checkout)
    if rng is None or in_range(installed(), *rng):
        return ""
    lo = rng[0]
    target = cache / lo
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{lo}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not any(target.glob("kernels-*.dist-info")):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps",
                            "--target", str(target), f"kernels=={lo}"], check=True, stdout=sys.stderr)  # fmt: skip
    return str(target)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print(pin(Path(args[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
