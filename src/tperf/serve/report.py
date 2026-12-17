"""A profiled `transformers serve` run as a time report.

    python -m tperf.serve.report <serve out dir> <profile dir> [--gpu <dir>] [--host <dir>]

Reads results.json and server.folded of `tperf.serve.bench --profile` and writes a profile directory that
tperf.memory.report and tperf.memory.publish read: profile.json (the run's model, commit and scenario, kind "serve"),
python_summary.json (the server's time per thread, by area of code and function), python.folded, then report.html
and time.html. With --gpu and --host, the out dirs of `tperf.serve.bench --record gpu` and `--record host` runs of the
same conversation: their recordings (gpu_summary.json, gpu_snapshot.pickle.gz, host.memray.bin) go in too, and
report.html is the server's memory report. A recording whose run says it failed (results.json "recording": the model's
process exited first, never started recording, ...) is left out, its error in profile.json "recordings", rather than
shown as a process that allocated nothing. Without either, it only points at the time report.
"""

import argparse
import json
import shutil
from pathlib import Path


RECORDINGS = {"gpu": ("gpu_summary.json", "gpu_snapshot.pickle.gz"), "host": ("host.memray.bin",)}


def convert(serve_dir: Path, profile_dir: Path, gpu_dir: Path | None = None, host_dir: Path | None = None) -> Path:
    serve_dir, profile_dir = Path(serve_dir), Path(profile_dir)
    results = json.loads((serve_dir / "results.json").read_text())
    summary = results.get("profile")
    if not summary:
        raise SystemExit(f"no profile in {serve_dir / 'results.json'} (run tperf.serve.bench with --profile)")
    args = results.get("args") or {}
    tokens = sum(t.get("completion_tokens") or 0 for t in results.get("turns") or [])
    summary["rate"] = args.get("profile_rate", 100)
    summary["serve"] = True
    for group in summary["groups"]:
        group["wall_seconds"] = summary.get("wall_s")
        group["tokens"] = tokens or None
    profile = {
        "model_id": results.get("model_id"),
        "commit_id": results.get("commit"),
        "kind": "serve",
        "serve": {
            "scenario": results.get("scenario"),
            **{k: args.get(k) for k in ("conversations", "turns", "max_tokens", "concurrency", "server_args")},
        },
        "error": results.get("error"),
        "marks": [],
    }
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "profile.json").write_text(json.dumps(profile))
    (profile_dir / "python_summary.json").write_text(json.dumps(summary))
    if (serve_dir / "server.folded").exists():
        shutil.copyfile(serve_dir / "server.folded", profile_dir / "python.folded")
    recordings = {}
    for kind, directory in (("gpu", gpu_dir), ("host", host_dir)):
        if not directory:
            continue
        recordings[kind] = recording_of(Path(directory))
        if recordings[kind].get("error"):
            print(f"{kind} recording left out: {recordings[kind]['error']}")
            continue
        for name in RECORDINGS[kind]:
            if (Path(directory) / name).exists():
                shutil.copyfile(Path(directory) / name, profile_dir / name)
    if recordings:
        profile["recordings"] = recordings
        (profile_dir / "profile.json").write_text(json.dumps(profile))

    from tperf.memory.report import build

    return build(profile_dir)


def recording_of(directory: Path) -> dict:
    """What a `--record` run says of its recording (results.json "recording"); {} for a run from before it said."""
    try:
        return json.loads((directory / "results.json").read_text()).get("recording") or {}
    except (OSError, ValueError):
        return {}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("serve_dir", type=Path)
    p.add_argument("profile_dir", type=Path)
    p.add_argument("--gpu", type=Path, help="out dir of a `tperf.serve.bench --record gpu` run")
    p.add_argument("--host", type=Path, help="out dir of a `tperf.serve.bench --record host` run")
    a = p.parse_args(argv)
    print(convert(a.serve_dir, a.profile_dir, a.gpu, a.host))


if __name__ == "__main__":
    main()
