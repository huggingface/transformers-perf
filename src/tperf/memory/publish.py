"""Publish `tperf memory profile` directories to the dataset, next to the rows of the run they profiled.

    python -m tperf.memory.publish <profile dir> --repo <dataset> --group <group id>

Uploads the report, the summaries it is rendered from (profile.json, gpu_summary.json, host_summary.json), memray's
flamegraph and capture, the python pass (summary and py-spy stacks), and the gzipped GPU snapshot (PyTorch's memory viewer) to memory/<YYYY-MM>/<group>/ (the group
is the run's group_id, so the dashboard can link a daily point to its report).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tperf.common import firefox_profile, pystacks
from tperf.memory import kernel_timeline


FILES = [
    *("report.html", "host-flamegraph.html", "profile.json", "gpu_summary.json", "host_summary.json"),
    *("host.memray.bin", "gpu_snapshot.pickle.gz", "python_summary.json", "python.folded", "time.html"),
    firefox_profile.FILENAME,
    kernel_timeline.FILENAME,
    kernel_timeline.DATA_FILENAME,
    *("device_trace.json.gz", "device_trace_host.json.gz"),
]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("profile_dir", type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument("--group", required=True)
    a = p.parse_args(argv)

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_url
    from tperf.memory.report import load_python_summary, time_report_page

    if not (a.profile_dir / "report.html").exists():
        raise SystemExit(f"no report.html in {a.profile_dir}")
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    path = f"memory/{month}/{a.group}"
    artifacts: dict[str, Path | bytes] = {
        name: a.profile_dir / name for name in FILES if (a.profile_dir / name).is_file()
    }
    if "python.folded" in artifacts:  # the Hub refuses the whole commit for a NUL in a text file
        folded = (a.profile_dir / "python.folded").read_text(errors="replace")
        artifacts["python.folded"] = pystacks.printable_folded(folded).encode("utf-8")
    if {"time.html", "profile.json"} <= artifacts.keys():
        public_files = {
            key: hf_hub_url(a.repo, f"{path}/{name}", repo_type="dataset")
            for key, name in (
                ("python_stacks", "python.folded"),
                ("firefox_profile", firefox_profile.FILENAME),
                ("device_trace", "device_trace.json.gz"),
                ("device_trace_host", "device_trace_host.json.gz"),
            )
            if name in artifacts
        }
        hosted_page = time_report_page(
            a.profile_dir,
            json.loads((a.profile_dir / "profile.json").read_text()),
            load_python_summary(a.profile_dir),
            public_files=public_files,
        )
        artifacts["time.html"] = hosted_page.encode("utf-8")
    operations = [
        CommitOperationAdd(path_in_repo=f"{path}/{name}", path_or_fileobj=source) for name, source in artifacts.items()
    ]
    HfApi().create_commit(
        operations=operations,
        repo_id=a.repo,
        repo_type="dataset",
        commit_message=f"Memory profile {a.group}",
    )
    print(f"memory profile -> {a.repo}/{path}")


if __name__ == "__main__":
    main()
