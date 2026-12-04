"""Run bisect jobs queued from the Transformers CI benchmarks page, one at a time.

Usage: BISECT_TOKEN_FILE=<file> tperf bisect worker [--once]

The dashboard never reaches the bench host: this worker polls it. Each loop:

  GET  <API>/benchmarks/bisect/next          204: nothing queued; 200: a job, now claimed by this worker
                                             {"id", "model", "scenario": {<one harness config>}, "bench_args",
                                              "good", "bad", "metric", "rounds", "min_change", "expected"}
  POST <API>/benchmarks/bisect/<id>/report   {"kind": "step", "step": {...}} after every A/B,
                                             {"kind": "done", "result": {<result.json>}} at the end,
                                             {"kind": "done", "result": {"state": "failed", "reason": ...}} on error

A job is the same thing as `tperf bisect` run by hand (tperf.bisect.run.run_job), so it reaches the bench host the
same way: over ssh to HOST. On the bench host itself, set HOST=<user>@localhost; in a bench pod, HOST=local (no ssh). Every A/B takes the daily run's lock
for its runs; the worker claims nothing while the lock is held.

The box's daily benchmark goes through the worker too when DAILY_AT_UTC is set (`tperf deploy --bisect-worker` sets it
and turns bench-daily.timer off): once that time has passed on a day it has not run yet, the worker runs
tperf.daily.main before claiming anything else (after the job in progress, if any), registers it on the dashboard
(POST <API>/benchmarks/bisect/daily) and reports each of its stages. The daily run does not depend on the dashboard:
when it cannot be reached, the run happens unreported.

Environment:
  BISECT_API          dashboard base URL (default: https://transformers-ci.huggingface.cool)
  BISECT_TOKEN_FILE   file holding the worker's service token (or BISECT_TOKEN)
  POLL                seconds between polls when idle (default: 60)
  QUIET_UTC           UTC hours in which no job is claimed, "<from>-<to>" (default: 1-5 when the timer runs the daily
                      benchmark, none when this worker does)
  DAILY_AT_UTC        "HH:MM": run the box's daily benchmark from this time each day (unset: bench-daily.timer does)
  DAILY_STATE         file holding the date of the last daily run started here (default: daily-last)
  BISECT_BOX          this box's name, for the logs (the dashboard knows the box from the token)
  GPUS                the two GPUs of each A/B (default "1 5": not the daily suites' GPUs 0 and 4; "0" on a one-GPU box)
  TP_NCORES           cores per rank of a parallel scenario's A/B (default: NCORES, lowered so both sides' ranks fit
                      on one NUMA node: g5.12xlarge's 24 cores give 5 per rank at TP2)
  TP_GPUS             the two GPU groups of a tensor/pipeline parallel scenario's A/B, e.g. "0,1 2,3" (default: from
                      GPU_NUMA_MAP, two GPUs of one NUMA node per side; one group on a two-GPU box, the sides in turn)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime

from tperf.common.benchlib import daily_lock_free, die, log

API = os.environ.get("BISECT_API", "https://transformers-ci.huggingface.cool").rstrip("/")
POLL = int(os.environ.get("POLL") or 60)


def token() -> str:
    if path := os.environ.get("BISECT_TOKEN_FILE"):
        with open(path) as f:
            return f.read().strip()
    return os.environ.get("BISECT_TOKEN") or die("set BISECT_TOKEN_FILE (or BISECT_TOKEN) to the worker's token")


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict | None]:
    req = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token()}",
            "Content-Type": "application/json",
            "User-Agent": "tperf-bisect",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        return e.code, None


def quiet_now(spec: str | None = None, now: datetime | None = None) -> bool:
    """True inside the QUIET_UTC window ("1-5": from 01:00 to 04:59 UTC; "22-2" wraps midnight)."""
    if spec is None:
        spec = os.environ.get("QUIET_UTC", "" if os.environ.get("DAILY_AT_UTC") else "1-5")
    if not spec:
        return False
    start, _, end = spec.partition("-")
    hour = (now or datetime.now(UTC)).hour
    lo, hi = int(start), int(end or start)
    return lo <= hour < hi if lo <= hi else hour >= lo or hour < hi


def daily_due(now: datetime | None = None) -> bool:
    """The daily benchmark is due: DAILY_AT_UTC has passed today and it has not started today. Without a state file
    (a fresh install) today counts as done, so installing the worker mid-day does not start a second daily run."""
    at = os.environ.get("DAILY_AT_UTC", "")
    if not at:
        return False
    now = now or datetime.now(UTC)
    state = os.environ.get("DAILY_STATE") or "daily-last"
    try:
        with open(state) as f:
            last = f.read().strip()
    except FileNotFoundError:
        with open(state, "w") as f:
            f.write(now.date().isoformat())
        return False
    hour, _, minute = at.partition(":")
    return now.date().isoformat() != last and (now.hour, now.minute) >= (int(hour), int(minute or 0))


def run_daily() -> int:
    """Run tperf.daily.main here, registered on the dashboard as a job of kind "daily" with one step per stage."""
    with open(os.environ.get("DAILY_STATE") or "daily-last", "w") as f:
        f.write(datetime.now(UTC).date().isoformat())  # first: a crash must not start it again in a loop
    log("Daily benchmark")
    proc = subprocess.Popen(
        [sys.executable, "-m", "tperf.daily.main"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    job_id, commit = None, ""
    for line in proc.stdout:
        print(line, end="", flush=True)
        if found := re.match(r"stages (\d+)\s*$", line):
            try:
                status, body = call("POST", "/benchmarks/bisect/daily", {"total": int(found[1])})
                job_id = str(body["id"]) if status == 201 and body else None
            except OSError as e:
                log(f"could not register the daily run: {e}")
        elif found := re.match(r"stage (ok|failed): (.+?)\s*$", line):
            if job_id:
                report(job_id, {"kind": "step", "step": {"label": found[2], "verdict": found[1]}})
        elif found := re.search(r"\bmain ([0-9a-f]{10}): ", line):
            commit = found[1]
    rc = proc.wait()
    if job_id:
        result = {"state": "done", "commit": commit} if rc == 0 else {
            "state": "failed", "commit": commit, "reason": f"tperf.daily.main exited {rc} (see journalctl on the box)"}  # fmt: skip
        report(job_id, {"kind": "done", "result": result})
    return rc


def report(job_id: str, body: dict) -> None:
    for attempt in range(5):  # a dashboard redeploy should not lose a step
        try:
            status, _ = call("POST", f"/benchmarks/bisect/{job_id}/report", body)
            if status < 500:
                if status >= 300:
                    log(f"report for {job_id} answered {status}")
                return
        except OSError as e:
            log(f"report for {job_id} failed: {e}")
        time.sleep(10 * (attempt + 1))


def ab_pr(pr: int, rounds: int, head: str = "") -> str:
    """`tperf ab <pr> <rounds>` with the environment as set (MODEL, SCENARIOS, BENCH_ARGS, GPUS, PUBLISH_REPO), output
    streamed; the A/B's results directory, or "" if it did not start. `head`, the commit the dashboard queued, goes to
    tperf ab as PR_HEAD: no GitHub API call (the boxes have no token, and share the 60 requests/hour of their IP)."""
    import re as _re

    from tperf.common.benchlib import PKG_SRC

    env = dict(os.environ, PROFILE="0")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PKG_SRC), env.get("PYTHONPATH", "")) if p)
    for k in ("BASE", "HEAD", "PR_HEAD"):  # the PR's merge base and head, as tperf ab picks them
        env.pop(k, None)
    if re.fullmatch(r"[0-9a-f]{40}", head or ""):
        env["PR_HEAD"] = head
    proc = subprocess.Popen(
        [sys.executable, "-m", "tperf.ab.run", str(pr), str(rounds)], env=env, stdout=subprocess.PIPE, text=True
    )
    out_dir = ""
    for line in proc.stdout:
        print(line, end="", flush=True)
        if found := _re.search(r"results in (\S+)\s*$", line):
            out_dir = found[1]
    proc.wait()  # exits 1 on a REGRESSION verdict too: the rows decide
    return out_dir


def run_pr(job: dict) -> None:
    """A PR bench: `tperf ab <pr>` (head against its merge base with main, GPUs swapped each round), once per model
    with its daily scenarios, published to the dataset like any `tperf ab`, so /benchmarks/pr-<n> shows the full
    report. One step per scenario: its change on the scenario's metric (its "metric", else the job's: e2e; the
    from_pretrained scenarios compare `load`), CI and `tperf ab compare`'s verdict, the same as that page."""
    from pathlib import Path

    from tperf.ab.compare import analyze
    from tperf.common.record import scenario_rows

    job_id, pr = str(job["id"]), int(job["pr"])
    metric, rounds = job.get("metric") or "e2e", int(job.get("rounds") or 6)
    log(f"Job {job_id}: PR #{pr}, {len(job['scenarios'])} scenarios")
    groups: dict[tuple, list[dict]] = {}
    for sc in job["scenarios"]:
        groups.setdefault(group_key(sc), []).append(sc)
    measured, ab_ids, commits = 0, [], {}
    for _key, scs in groups.items():
        try:
            with scenario_env(group_spec(scs)):
                out_dir = ab_pr(pr, rounds, str(job.get("head") or ""))
        except ValueError as e:  # this box cannot run the group (e.g. TP on a one-GPU box)
            log(f"Job {job_id}: skipped {len(scs)} scenario(s): {e}")
            out_dir = ""
        rows = [r for d in sorted(Path(out_dir).glob("round*-*")) if (d / "manifest.json").exists()
                for r in scenario_rows(d)] if out_dir else []  # fmt: skip
        if out_dir:
            ab_ids.append(Path(out_dir).name.removeprefix("ab-"))
        entries = analyze(rows)["scenarios"] if rows else []
        for sc in scs:
            step = {"model": sc["model"], "scenario": sc["label"], "metric": sc.get("metric") or metric}
            entry = next((e for e in entries if e["pairs"] and same_scenario(e["pairs"][0][1]["base"], sc)),
                         None)  # fmt: skip
            name = sc.get("metric") or metric
            m = next((m for m in entry["metrics"] if m["name"] == name), None) if entry else None
            if m is None:
                step.update(change=None, ci=None, verdict="failed to run")
            else:
                measured += 1
                base_row, head_row = entry["pairs"][0][1]["base"], entry["pairs"][0][1]["head"]
                commits = {"base": base_row.get("commit_id"), "head": head_row.get("commit_id")}
                step.update(change=round(m["change_pct"], 2), ci=[round(c, 2) for c in m["ci"]],
                            verdict=m["verdict"], rounds=entry["rounds"], **commits)  # fmt: skip
                u = unit(m.get("column", ""))
                step.update({f"base_{u}": m["base"], f"head_{u}": m["head"]})
            report(job_id, {"kind": "step", "step": step})
    result = {"state": "done" if measured else "failed", "page": f"/benchmarks/pr-{pr}", "ab_ids": ab_ids, **commits}
    if not measured:
        result["reason"] = "no scenario ran (see the worker log)"
    report(job_id, {"kind": "done", "result": result})


def unit(column: str) -> str:
    """A result column's unit, for a step's base_<unit> / head_<unit>: e2e_ms_median -> ms, startup_load_time_s -> s."""
    parts = column.removesuffix("_median").split("_")
    return parts[-1] if len(parts) > 1 and parts[-1] in ("ms", "s", "mb") else "value"


def kind(sc: dict) -> str:
    """generation (the harness on one GPU), parallel (the harness under torchrun: TP and/or PP), serve, processors."""
    if sc.get("bench"):  # set by the dashboard's snapshot (a job's own "kind" is pr or bisect)
        return sc["bench"]
    return "serve" if sc.get("serve") else "processors" if sc.get("processors") else "generation"


def group_key(sc: dict) -> tuple:
    """Scenarios one `tperf ab` runs together: same model, bench arguments and launch. Every processor scenario goes
    in one run (each names its own checkpoint)."""
    k = kind(sc)
    if k == "processors":
        return (k,)
    if k == "serve":
        return (k, sc["model"], sc["serve"])
    return (k, sc["model"], sc.get("bench_args") or "", int(sc.get("tp") or 1))


def tp_gpus(tp: int, numa_map: list[int] | None = None) -> str:
    """GPU groups for a TP-sized A/B: TP_GPUS, else two groups of `tp` GPUs, each on one NUMA node, or one group (the
    sides in turn) when the box has fewer GPUs. ValueError when it has fewer than `tp`."""
    if os.environ.get("TP_GPUS"):
        return os.environ["TP_GPUS"]
    if numa_map is None:
        numa_map = [int(n) for n in (os.environ.get("GPU_NUMA_MAP") or "0 0 0 0 1 1 1 1").split()]
    groups: list[str] = []
    by_node: dict[int, list[int]] = {}
    for gpu, node in enumerate(numa_map):
        by_node.setdefault(node, []).append(gpu)
    for gpus in by_node.values():
        for i in range(0, len(gpus) - tp + 1, tp):
            groups.append(",".join(str(g) for g in gpus[i : i + tp]))
    if not groups:
        raise ValueError(f"this box has no {tp} GPUs on one NUMA node")
    # one group per node first, so the two sides share no node when the box has two
    nodes = {numa_map[int(g.split(",")[0])] for g in groups}
    if len(nodes) > 1:
        first = {}
        for g in groups:
            first.setdefault(numa_map[int(g.split(",")[0])], g)
        groups = list(first.values())
    return " ".join(groups[:2])


def tp_ncores(tp: int, sides: int = 2, node_cores: int | None = None) -> int:
    """Cores per rank for a TP-sized A/B: TP_NCORES, else NCORES capped so sides x tp ranks fit on one node's
    physical cores (`tperf ab` skips each node's first core)."""
    if os.environ.get("TP_NCORES"):
        return int(os.environ["TP_NCORES"])
    ncores = int(os.environ.get("NCORES") or 8)
    if node_cores is None:
        try:
            out = subprocess.run(["lscpu", "-p=CORE,NODE"], text=True, capture_output=True).stdout
        except OSError:  # not on the bench host (no lscpu): keep NCORES
            out = ""
        per_node: dict[str, set[str]] = {}
        for line in out.splitlines():
            if line and not line.startswith("#"):
                core, node = line.split(",")[:2]
                per_node.setdefault(node, set()).add(core)
        node_cores = min((len(c) for c in per_node.values()), default=ncores * sides * tp + 1)
    return max(1, min(ncores, (node_cores - 1) // (sides * tp)))


def group_spec(scs: list[dict]) -> dict:
    """scenario_env's settings for one group of a PR bench."""
    sc = scs[0]
    k = kind(sc)
    if k == "processors":
        return {"model": sc["model"], "processors": [s["processors"] for s in scs]}
    if k == "serve":
        return {"model": sc["model"], "serve": sc["serve"]}
    spec = {"model": sc["model"], "bench_args": sc.get("bench_args") or "", "scenarios": [s["scenario"] for s in scs]}
    if k == "parallel":
        tp = int(sc.get("tp") or 2)
        gpus = tp_gpus(tp)
        spec.update(tp=tp, gpus=gpus, ncores=tp_ncores(tp, sides=2 if " " in gpus else 1))
    return spec


def same_scenario(row: dict, sc: dict) -> bool:
    """Whether a result row ran this PR bench scenario. A serve or processors scenario by its name; a harness config by
    the attention, compiled or not (and the compile mode when the config names one), continuous batching, kernelize
    and pipeline stages. A PR bench runs compiled and uncompiled scenarios of the same attention side by side, so the
    attention alone does not tell them apart."""
    k = kind(sc)
    if k == "serve":
        return row.get("scenario") == f"serve:{sc['serve']}"
    if k == "processors":  # by name, whatever thread count each run had (the A/B's is NCORES): `...-t<threads>`
        return re.sub(r"-t\d+$", "", row.get("scenario") or "") == re.sub(
            r"-t\d+$", "", f"processors:{sc.get('name')}"
        )
    config = sc.get("scenario") or {}
    if (row.get("pp_size") or 1) != (config.get("pp_size") or 1):
        return False
    if row.get("attn_implementation") != config.get("attn_implementation"):
        return False
    if "compile_kwargs" in config:
        mode = (config["compile_kwargs"] or {}).get("mode")
        if row.get("compile_mode") is None or (mode is not None and row["compile_mode"] != mode):
            return False
    elif row.get("compile_mode") is not None:
        return False
    return bool(row.get("continuous_batching")) == bool(config.get("continuous_batching")) and bool(
        row.get("kernelize")
    ) == bool(config.get("kernelize"))


class scenario_env:
    """`tperf ab`'s environment for one scenario or group, restored afterwards: MODEL, then SCENARIOS (a jsonl of
    harness configs) and BENCH_ARGS, with TP and GPUS for a parallel one; SERVE for a serve scenario; PROCESSORS (a
    jsonl of tperf.processors.bench scenarios, no profile) for processor ones."""

    KEYS = ("MODEL", "SCENARIOS", "BENCH_ARGS", "TP", "GPUS", "SERVE", "PROCESSORS", "PROFILE", "NCORES")

    def __init__(self, sc: dict):
        self.sc = sc

    def __enter__(self):
        lines = self.sc.get("processors") or self.sc.get("scenarios") or [self.sc.get("scenario") or {}]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for config in lines:
                f.write(json.dumps(config) + "\n")
            self.path = f.name
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        for k in ("SCENARIOS", "BENCH_ARGS", "TP", "SERVE", "PROCESSORS"):
            os.environ.pop(k, None)
        os.environ["MODEL"] = self.sc["model"]
        if self.sc.get("serve"):
            os.environ["SERVE"] = self.sc["serve"]
        elif self.sc.get("processors"):
            os.environ.update(PROCESSORS=self.path, PROFILE="0")
        else:
            os.environ["SCENARIOS"] = self.path
            if self.sc.get("bench_args"):
                os.environ["BENCH_ARGS"] = self.sc["bench_args"]
        if int(self.sc.get("tp") or 1) > 1:
            os.environ.update(TP=str(self.sc["tp"]), GPUS=self.sc.get("gpus") or tp_gpus(int(self.sc["tp"])))
            os.environ["NCORES"] = str(self.sc.get("ncores") or tp_ncores(int(self.sc["tp"])))

    def __exit__(self, *exc):
        os.unlink(self.path)
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def local_gpus() -> int:
    """GPUs on this machine (the worker runs on the bench box); 0 when nvidia-smi cannot tell."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return len(out.splitlines())


def run(job: dict) -> None:
    # every job: not the daily suites' GPUs 0 and 4; a one-GPU box (a pod) runs the sides in turn on its GPU
    os.environ.setdefault("GPUS", "0" if local_gpus() == 1 else "1 5")
    if job.get("kind") == "pr":
        try:
            run_pr(job)
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- die() exits; a job must still end
            reason = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
            traceback.print_exc()
            report(str(job["id"]), {"kind": "done", "result": {"state": "failed", "reason": reason or "failed"}})
        return
    from tperf.bisect.run import run_job

    job_id = str(job["id"])
    log(f"Job {job_id}: {job['model']} {job['good'][:10]}..{job['bad'][:10]}")
    spec = {"model": job["model"], "bench_args": job.get("bench_args") or "", "scenario": job.get("scenario")}
    if kind(job) == "parallel":
        spec.update(tp=int(job.get("tp") or 2))
    elif kind(job) == "serve":
        spec["serve"] = job["serve"]
    elif kind(job) == "processors":
        spec["processors"] = [job["processors"]]
    try:
        with scenario_env(spec):
            data, _ = run_job(
                job["good"],
                job["bad"],
                job.get("metric") or "e2e",
                int(job.get("rounds") or 4),
                float(job.get("min_change") or 1.0),
                float(job["expected"]) if job.get("expected") is not None else None,
                lambda step: report(job_id, {"kind": "step", "step": asdict(step)}),
            )
        report(job_id, {"kind": "done", "result": data})
    except (Exception, SystemExit) as e:  # noqa: BLE001 -- die() exits; a job must still end
        reason = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
        traceback.print_exc()
        report(job_id, {"kind": "done", "result": {"state": "failed", "reason": reason or "the worker stopped"}})


def poll_once() -> bool:
    """Claim and run one job; False if there was none (or it was not the time to take one)."""
    if quiet_now() or not daily_lock_free():
        return False
    status, job = call("GET", "/benchmarks/bisect/next")
    if status == 204:
        return False
    if status != 200 or not job:
        log(f"GET /benchmarks/bisect/next answered {status}")
        return False
    run(job)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="poll once, run the job if there is one, and exit")
    args = parser.parse_args(argv)
    token()  # fail now, not at the first job
    while True:
        try:
            ran = daily_due() and run_daily() is not None
            ran = ran or poll_once()
        except OSError as e:
            log(f"poll failed: {e}")
            ran = False
        if args.once:
            return 0
        if ran and os.environ.get("INVOCATION_ID"):
            # under systemd (Restart=always): exit after a job, so the next one runs the package as deployed now
            return 0
        if not ran:
            time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
