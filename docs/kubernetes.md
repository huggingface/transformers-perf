# Bench boxes on Kubernetes

A bench box can be a Kubernetes pod instead of a VM: one GPU, an unprivileged container running the bench image
(`/opt/bench` laid out by `tperf/host/install.py` at image build time, as `tperf host install` + `tperf deploy` leave a
VM), on a node tuned for benchmarks.

## Pointing tperf at one

```bash
export HOST=k8s://<kube context>/<namespace>/<pod>   # or [host] ssh = "k8s://..." in tperf.toml
NCORES=6 tperf baselines run
MODEL=Qwen/Qwen3-0.6B NCORES=6 tperf generation run 3
MODEL=Qwen/Qwen3-0.6B NCORES=6 tperf ab <pr>   # one GPU: the sides run in turn, alternating which goes first
```

A `k8s://` host makes every remote command a `kubectl exec -i` (`tperf/common/kexec.py`), and files move as tar
streams (the image has no ssh, scp or rsync). Inside the pod, the queue worker uses `HOST=local`: commands run there,
with no ssh to localhost.

## What tperf expects of the pod and its node

`tperf/host/prepare.py` cannot run on a container OS (no apt, systemd or grub; read-only host). Its settings move:

| prepare.py | On Kubernetes |
|---|---|
| sysctls (`numa_balancing`, `randomize_va_space`, watchdogs, `stat_interval`), THP madvise, KSM off | node settings |
| `isolcpus=managed_irq`, IRQs on housekeeping cores | node kernel parameters, `irqaffinity` |
| benchmark cores no one else uses | kubelet static CPU manager: an exclusive cpuset per pod, housekeeping cores reserved |
| GPU persistence mode, SM/memory clock lock (`GPU_SM_CLOCK`) | node, at boot |
| driver pinned (apt hold) | the node image version |
| daemons and timers masked | nothing to mask on a container OS; DaemonSets stay on the reserved cores |
| page cache dropped before each run | the pod's **tuner sidecar** (`tperf/host/pod_tune.py serve`, privileged): the benchmark container asks it over a Unix socket (`apply`, `status`; nothing else is accepted) |
| a local NVMe disk for `HF_HOME` and compile caches | an instance-store volume mounted at `/opt/bench/cache` (`[host] cache`, `BENCH_CACHE`) |

Without a sidecar (`/run/tperf-tune/tune.sock` absent) runs go ahead and say the page cache was not dropped.

What tperf adapts to by itself in a pod:

- **Cores come from the cpuset.** `cpus_for` picks among the CPUs the pod may use; the housekeeping core is already
  outside it. Set `NCORES` to what the pod has (the default, 8, is a VM's).
- **No `--membind` on one NUMA node**: it binds nothing there, and a pod's seccomp profile refuses `set_mempolicy`.
- **One GPU**: `tperf ab` and the queue worker default to `GPUS=0` (sides in turn); the daily run takes
  `SUITE_GPUS="<suite>=0 ..."` and runs suites sharing the GPU in turn.
- **The daily run and the worker**: `tperf bisect worker` with `HOST=local` and `DAILY_AT_UTC` runs both, as the pod's
  main process (no systemd units, no `tperf deploy`: a new tperf is a new image). `HF_TOKEN_PATH` and
  `BISECT_TOKEN_FILE` point at mounted secrets.

## GitHub Actions bench runners

The bench runner groups run a job's containers through dind, on the pod's exclusive cpuset and GPU; the runner
container itself sits on the housekeeping cores. So tperf runs in a `docker run` of the bench image, with
`TPERF_CONTAINER=1` (it is tuned from outside, like a pod: no `KUBERNETES_SERVICE_HOST` reaches a dind container) and
the checkout's `src/` mounted over `/opt/bench/src`. A privileged `pod_tune.py serve` container shares the tuner socket
volume. See `.github/workflows/runner-experiment.yml` (manual, one GPU, publishes nothing).

`.github/workflows/daily.yml` runs the daily there (03:00 UTC, every suite on the one GPU in turn, the tensor parallel
suite left out) and publishes it like a bench box. The container cannot reach the EC2 metadata service, so the rows'
`instance_type` comes from `TPERF_INSTANCE_TYPE`; the dashboard's box list matches it. The Hub token (write on the
dataset, read on the gated models) is the `HF_TOKEN` secret of the `bench-publish` environment, which only `main` may
use.
