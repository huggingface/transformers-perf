"""Export counted py-spy stacks to a compact Gecko profile for Firefox Profiler."""

import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from tperf.common.pystacks import area_of, parse_frame

FILENAME = "host.firefox.json.gz"


def write_profile(folded: Path, destination: Path, rate: float) -> None:
    """Preserve each stack and count. Folded stacks have no chronological order or per-sample timestamps."""
    if rate <= 0:
        raise ValueError("The sampling rate must be positive")
    interval = 1000 / rate
    frames: dict[str, int] = {}
    prefixes: dict[tuple[int | None, int], int] = {}
    categories: dict[str, int] = {"Other": 0}
    frame_rows = []
    samples = []
    with folded.open(encoding="utf-8") as lines:
        for line in lines:
            stack, _, count = line.rstrip().rpartition(" ")
            if not stack or not count.isdigit():
                continue
            prefix = None
            for label in stack.split(";"):
                frame = frames.get(label)
                if frame is None:
                    frame = frames[label] = len(frames)
                    _, file, _ = parse_frame(label)
                    area = area_of(file) if file else "Other"
                    category = categories.setdefault(area, len(categories))
                    frame_rows.append([frame, False, 0, None, None, None, category, 0])
                prefix = prefixes.setdefault((prefix, frame), len(prefixes))
            start = len(samples)
            samples.extend([prefix, i * interval, None] for i in range(start, start + int(count)))

    thread = {
        "name": "Host stacks (unordered samples)",
        "processType": "default",
        "pid": 1,
        "tid": 1,
        "registerTime": 0,
        "unregisterTime": None,
        "processStartupTime": 0,
        "processShutdownTime": None,
        "stringTable": list(frames),
        "frameTable": {
            "schema": {
                "location": 0,
                "relevantForJS": 1,
                "innerWindowID": 2,
                "implementation": 3,
                "line": 4,
                "column": 5,
                "category": 6,
                "subcategory": 7,
            },
            "data": frame_rows,
        },
        "stackTable": {"schema": {"prefix": 0, "frame": 1}, "data": list(prefixes)},
        "samples": {"schema": {"stack": 0, "time": 1, "eventDelay": 2}, "data": samples},
        "markers": {
            "schema": {"name": 0, "startTime": 1, "endTime": 2, "phase": 3, "category": 4, "data": 5},
            "data": [],
        },
    }
    palette = ("grey", "blue", "purple", "green", "orange", "magenta", "yellow")
    profile = {
        "meta": {
            "version": 24,
            "interval": interval,
            "startTime": 0,
            "product": "py-spy · aggregated host stacks",
            "symbolicated": True,
            "markerSchema": [],
            "categories": [
                {"name": area, "color": palette[i % len(palette)], "subcategories": ["Other"]}
                for area, i in categories.items()
            ],
        },
        "libs": [],
        "processes": [],
        "threads": [thread],
        "pausedRanges": [],
    }
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as out:
            json.dump(profile, out, separators=(",", ":"), allow_nan=False)
        path.chmod(folded.stat().st_mode & 0o666)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
