"""`ssh HOST COMMAND` for a bench box that is a Kubernetes pod: `kubectl exec -i` into it, COMMAND run by bash.

Usage: python kexec.py k8s://<context>/<namespace>/<pod> <command words...>
       python kexec.py local <command words...>      # this machine: the worker inside the bench pod

benchlib uses it in place of ssh when HOST is a k8s:// URL, so every `[*SSH, HOST, command]` works unchanged: the
words after the host are joined with spaces and run by the remote shell (ssh's semantics), stdin is forwarded and the
exit status is the command's. Run as a file, not as a module: standard library only, no package import.
"""

import os
import sys

PREFIX = "k8s://"


def parse(host: str) -> tuple[str, str, str]:
    """(context, namespace, pod) of a k8s://<context>/<namespace>/<pod> host. The context may itself hold slashes
    (it never does in practice, but namespace and pod never can): the last two components are namespace and pod."""
    if not host.startswith(PREFIX):
        raise ValueError(f"not a k8s:// host: {host!r}")
    parts = host[len(PREFIX) :].rsplit("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"expected k8s://<context>/<namespace>/<pod>, got {host!r}")
    return parts[0], parts[1], parts[2]


def argv(host: str, command: str) -> list[str]:
    if host == "local":
        return ["bash", "-c", command]
    context, namespace, pod = parse(host)
    return ["kubectl", "--context", context, "-n", namespace, "exec", "-i", pod, "--", "bash", "-c", command]


def main(args: list[str]) -> None:
    if len(args) < 2:
        sys.exit("usage: kexec.py k8s://<context>/<namespace>/<pod>|local <command...>")
    try:
        cmd = argv(args[0], " ".join(args[1:]))
    except ValueError as e:
        sys.exit(str(e))
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
