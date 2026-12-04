#!/usr/bin/env python3
"""The per-run tuning a bench pod cannot do itself: drop the node's page cache, as tperf/host/prepare.py apply does.

Usage: pod_tune.py serve [--socket PATH]   # the tuner sidecar: privileged, root, shares PATH's directory with the bench
       pod_tune.py apply | status          # the bench container (unprivileged): ask the sidecar

The benchmark container runs PR code, so it gets no privilege. A privileged sidecar in the same pod serves two words
over a Unix socket in a shared emptyDir: `apply` (sync, then drop the page cache, so each run reads its checkpoint
from disk like the first run on a VM) and `status`. Nothing else is accepted. Everything else prepare.py does is the
node's: kernel parameters and sysctls (node settings), GPU clocks (locked at boot), see docs/kubernetes.md.

Client exit status: 0 done, 1 the sidecar reported an error, 3 no sidecar in this pod (the socket does not exist).
Standalone, standard library only: piped to `python3 -` by tperf (tune_host) and run by tperf.daily.main.
"""

import argparse
import os
import socket
import sys
import time

SOCKET = os.environ.get("TPERF_TUNE_SOCKET") or "/run/tperf-tune/tune.sock"
COMMANDS = ("apply", "status")


def cached_mb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("Cached:"):
                return int(line.split()[1]) // 1024
    return -1


def handle(command: str, state: dict) -> str:
    if command == "apply":
        before = cached_mb()
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        state["drops"] += 1
        state["last"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return f"ok: page cache dropped ({before} -> {cached_mb()} MB cached)\n"
    return f"tuner sidecar: up, {state['drops']} page-cache drops, last {state['last'] or 'never'}\n"


def serve(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    os.chmod(path, 0o666)  # the bench container's user (uid 1000) connects
    srv.listen(4)
    print(f"pod_tune: serving {', '.join(COMMANDS)} on {path}", flush=True)
    state = {"drops": 0, "last": ""}
    while True:
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(10)
            try:
                command = conn.recv(64).decode(errors="replace").strip()
                reply = handle(command, state) if command in COMMANDS else f"error: unknown command {command!r}\n"
            except OSError as e:
                reply = f"error: {e}\n"
            print(f"pod_tune: {command!r} -> {reply.strip()}", flush=True)
            try:
                conn.sendall(reply.encode())
            except OSError:
                pass


def ask(command: str, path: str) -> int:
    if not os.path.exists(path):
        print(f"no tuner sidecar ({path} does not exist)")
        return 3
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(120)  # sync can take a while after a large download
        s.connect(path)
        s.sendall(command.encode())
        s.shutdown(socket.SHUT_WR)
        reply = b"".join(iter(lambda: s.recv(4096), b"")).decode()
    print(reply, end="")
    return 1 if reply.startswith("error") else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["serve", *COMMANDS])
    p.add_argument("--socket", default=SOCKET)
    a = p.parse_args(argv)
    if a.command == "serve":
        serve(a.socket)
        return 0
    return ask(a.command, a.socket)


if __name__ == "__main__":
    sys.exit(main())
