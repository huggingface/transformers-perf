import pytest

from tperf.common import benchlib
from tperf.common.kexec import argv, parse


def test_parse_k8s_host():
    assert parse("k8s://org:cluster/bench/box-1") == ("org:cluster", "bench", "box-1")
    for bad in ("ubuntu@10.0.0.1", "k8s://ctx/pod", "k8s://ctx//pod"):
        with pytest.raises(ValueError):
            parse(bad)


def test_kexec_runs_the_joined_command_under_bash():
    cmd = argv("k8s://c/ns/p", "echo hi && true")
    assert cmd == ["kubectl", "--context", "c", "-n", "ns", "exec", "-i", "p", "--", "bash", "-c", "echo hi && true"]


def g5_rows(ncpus: int) -> list[tuple[int, int, int]]:
    """lscpu -p=CPU,CORE,NODE of a one-node g5: cpu i and i + ncpus/2 are hyperthread siblings."""
    half = ncpus // 2
    return [(cpu, cpu % half, 0) for cpu in range(ncpus)]


def test_vm_skips_the_first_core_and_siblings():
    rows = g5_rows(16)
    assert benchlib.pick_cpus(rows, frozenset(range(16)), 0, 6) == [1, 2, 3, 4, 5, 6]


def test_pod_uses_its_cpuset_without_skipping_again():
    # a pod whose cpuset leaves the node's housekeeping cores (0 and 7, and their siblings) out
    rows = g5_rows(16)
    allowed = frozenset([*range(1, 7), *range(9, 15)])
    assert benchlib.pick_cpus(rows, allowed, 0, 6) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(SystemExit, match="6 usable cores"):
        benchlib.pick_cpus(rows, allowed, 0, 8)


def test_numactl_drops_membind_on_one_node(monkeypatch):
    monkeypatch.setattr(benchlib, "numa_nodes", lambda: [0])
    assert benchlib.numactl("1,2", 0) == ["numactl", "--physcpubind=1,2"]
    monkeypatch.setattr(benchlib, "numa_nodes", lambda: [0, 1])
    assert benchlib.numactl("1,2", 1) == ["numactl", "--physcpubind=1,2", "--membind=1"]


def test_kexec_local_runs_here():
    assert argv("local", "echo hi") == ["bash", "-c", "echo hi"]


def test_pod_tune_without_sidecar_exits_3(tmp_path, capsys):
    from tperf.host import pod_tune

    assert pod_tune.ask("apply", str(tmp_path / "none.sock")) == 3
    assert "no tuner sidecar" in capsys.readouterr().out


def test_pod_tune_serves_status_and_refuses_anything_else(capsys):
    import tempfile
    import threading
    import time

    from tperf.host import pod_tune

    sock = tempfile.mkdtemp() + "/tune.sock"  # short: AF_UNIX paths are limited to ~100 bytes
    threading.Thread(target=pod_tune.serve, args=(sock,), daemon=True).start()
    for _ in range(100):
        if __import__("os").path.exists(sock):
            break
        time.sleep(0.01)
    assert pod_tune.ask("status", sock) == 0
    assert "tuner sidecar: up, 0 page-cache drops" in capsys.readouterr().out
    assert pod_tune.ask("rm -rf /", sock) == 1
    assert "unknown command" in capsys.readouterr().out


def test_daily_cpus_for_in_a_pod(monkeypatch):
    import subprocess as sp

    from tperf.daily import main as daily

    lscpu = "# CPU,CORE,NODE\n" + "".join(f"{c},{c % 8},0\n" for c in range(16))

    def run(args, **kw):  # lscpu -p=CPU,CORE,NODE, or -p=NODE
        return sp.CompletedProcess(args, 0, stdout=lscpu if "CORE" in args[1] else "# NODE\n" + "0\n" * 16)

    monkeypatch.setattr(daily.subprocess, "run", run)
    monkeypatch.setattr(daily, "allowed_cpus", lambda: {*range(1, 7), *range(9, 15)})
    assert daily.cpus_for(0, cores=6) == "1,2,3,4,5,6"
    assert daily.pin("1,2", 0) == ["numactl", "--physcpubind=1,2"]
    monkeypatch.setattr(daily, "allowed_cpus", lambda: set(range(16)))
    assert daily.cpus_for(0, cores=3) == "1,2,3"  # a VM: core 0 is housekeeping


def test_tperf_container_counts_as_a_pod(monkeypatch):
    # a GitHub Actions job container on a bench runner sets TPERF_CONTAINER: tuned from outside, like a pod
    import importlib

    monkeypatch.setenv("HOST", "local")
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setenv("TPERF_CONTAINER", "1")
    try:
        lib = importlib.reload(benchlib)
        assert lib.KUBE and lib.IN_CONTAINER and lib.CACHE == "/opt/bench/cache"
        monkeypatch.delenv("TPERF_CONTAINER")
        lib = importlib.reload(benchlib)
        assert not lib.KUBE and lib.LOCAL
    finally:
        monkeypatch.undo()
        importlib.reload(benchlib)
