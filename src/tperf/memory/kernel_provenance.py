"""Runtime Kernel Hub callers from one host + device capture. CUDA implementation names stay intact."""

import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def loaded_kernels():
    """Snapshot after generation, including lazy loads. Importing the loader here would change the inventory."""
    loader = sys.modules.get("kernels")
    snapshot = getattr(loader, "get_loaded_kernels", None)
    if snapshot is None:
        return [], "registry unavailable" if loader else "loader not imported"
    entries = []
    for kernel in snapshot():
        module = kernel.module
        origin = getattr(module, "__file__", None)
        info = getattr(kernel, "repo_info", None)
        entries.append(
            {
                "module": module.__name__,
                "directory": str(Path(origin).parent) if origin else None,
                "repo_id": info.repo_id if info else None,
                "revision": str(info.revision) if info and info.revision else None,
            }
        )
    return entries, "available"


def graph_tags():
    """PyTorch maps each graph node tools ID to a singleton list containing its merged annotation."""
    from torch.cuda.graph_annotations import get_kernel_annotations

    return {
        node: tags[0]
        for node, tags in get_kernel_annotations().items()
        if len(tags) == 1 and isinstance(tags[0], dict)
    }


@contextmanager
def capture_hub_nodes(torch):
    """Mark work submitted inside loaded Hub modules while Inductor captures CUDA graphs."""
    status = {"status": "unavailable", "captures": 0}
    try:
        from torch.cuda.graph_annotations import is_available, mark_kernels
    except ImportError:
        yield status
        return
    if not is_available():
        yield status
        return

    graph = torch.cuda.graph
    # Walking graph edges works with Kineto on the CUDA 13.2 bench image and needs no CUPTI subscription.
    settings = {"enable_annotations": True, "annotation_config": {"backend": "edge_walk", "key_by": "exec"}}
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        try:
            sample = torch.ones(1, device="cuda")
            probe = torch.cuda.CUDAGraph()
            with graph(probe, **settings), mark_kernels({"tperf_probe": True}, backward=False):
                sample.add_(1)
            if not any(a.get("tperf_probe") for a in graph_tags().values()):
                raise RuntimeError("no graph node annotations")
            del probe, sample
        except (RuntimeError, ImportError, TypeError, ValueError) as exc:
            status["detail"] = str(exc)
        else:
            status["status"] = "enabled"

    if status["status"] != "enabled":
        yield status
        return

    class HubCapture(graph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**settings, **kwargs})

        def __enter__(self):
            inventory, _ = loaded_kernels()
            modules = defaultdict(set)
            for k in inventory:
                modules[k["module"]].add((k["repo_id"], k["revision"]))
            scopes = []
            self.tracing = bool(modules) and sys.getprofile() is None

            def on_call(frame, event, arg):
                if event == "return" and scopes and scopes[-1][0] is frame:
                    scopes.pop()[2].__exit__(None, None, None)
                elif event == "call":
                    module = frame.f_globals.get("__name__", "")
                    namespace = module.partition(".")[0]
                    if module == "torch._ops" and frame.f_code.co_name == "__call__":
                        op = frame.f_locals.get("self")
                        if isinstance(op, torch._ops.OpOverload):
                            namespace = op.namespace
                        elif isinstance(op, torch._ops.OpOverloadPacket):
                            namespace = op._qualified_op_name.partition("::")[0]
                    owners = modules.get(namespace)
                    if owners and len(owners) == 1:
                        repo, revision = next(iter(owners))
                        if repo and (not scopes or scopes[-1][1] != (repo, revision)):
                            marker = mark_kernels({"Hub caller": repo, "Hub revision": revision}, backward=False)
                            marker.__enter__()
                            scopes.append((frame, (repo, revision), marker))

            result = super().__enter__()
            status["captures"] += 1
            if self.tracing:
                sys.setprofile(on_call)
            return result

        def __exit__(self, *exc):
            if self.tracing:
                sys.setprofile(None)
            return super().__exit__(*exc)

    with torch.autograd.grad_mode.set_multithreading_enabled(False), patch.object(torch.cuda, "graph", HubCapture):
        yield status


def annotate(events, inventory, annotations):
    """Annotate individual launches. Correlations never cross captures. Replay requires exact graph-node evidence."""
    # A module can have multiple registry entries. Only unique origins are evidence.
    directories = defaultdict(set)
    namespaces = defaultdict(set)
    for entry in inventory:
        owner = (entry["repo_id"], entry["revision"])
        namespaces[entry["module"]].add(owner)
        if entry["directory"]:
            directories[entry["directory"].rstrip("/") + "/"].add(owner)
    roots = sorted(directories, key=len, reverse=True)

    def unique(owners):
        if owners and len(owners) == 1:
            owner = next(iter(owners))
            if owner[0]:
                return owner
        return None

    def path_owner(path):
        for root in roots:
            if path.startswith(root):
                return unique(directories[root])
        return None

    frames = defaultdict(list)
    launches = {}
    ops = {}
    for e in events if inventory else ():
        if e.get("ph") != "X":
            continue
        args = e.get("args") or {}
        cat = e.get("cat")
        if cat == "python_function":
            owner = path_owner(e["name"].partition("(")[0])
            if owner:
                frames[e.get("pid"), e.get("tid")].append((e["ts"], e["ts"] + e["dur"], owner))
        elif cat == "cpu_op" and args.get("External id"):
            owner = unique(namespaces.get(e["name"].partition("::")[0]))
            if owner:
                ops[e.get("pid"), args["External id"]] = owner
        elif cat in ("cuda_runtime", "cuda_driver") and "Launch" in e["name"] and args.get("correlation"):
            key = args["correlation"]
            launches[key] = None if key in launches else e

    # Sweep each CPU thread's launch calls against only the Hub-owned Python frames.
    callers = {}
    by_thread = defaultdict(list)
    for key, launch in launches.items():
        if launch and "GraphLaunch" not in launch["name"]:
            by_thread[launch.get("pid"), launch.get("tid")].append((launch["ts"], key, launch))
    for thread, calls in by_thread.items():
        spans = iter(sorted(frames[thread], key=lambda f: (f[0], -f[1])))
        upcoming = next(spans, None)
        active = []
        for start, key, launch in sorted(calls, key=lambda x: x[0]):
            while upcoming and upcoming[0] <= start:
                active.append(upcoming)
                upcoming = next(spans, None)
            active = [frame for frame in active if frame[1] > start]
            owner = ops.get((thread[0], launch["args"].get("External id")))
            if owner:
                callers[key] = (*owner, "custom operator")
            elif active and active[-1][1] >= start + launch["dur"]:
                callers[key] = (*active[-1][2], "Python frame")

    nodes = {
        node: (a["Hub caller"], a.get("Hub revision"), "graph capture")
        for node, a in annotations.items()
        if a.get("Hub caller")
    }

    observed = graphed = total = 0
    for e in events:
        if e.get("cat") != "kernel" or e.get("ph") != "X" or e.get("dur", 0) <= 0:
            continue
        total += 1
        args = e.get("args") or {}
        node = args.get("graph node id", 0)
        if node or args.get("graph id"):
            graphed += 1
            caller = nodes.get(node)
        else:
            caller = callers.get(args.get("correlation"))
        if caller:
            args["Hub caller"], args["Hub revision"], args["Hub evidence"] = caller
            observed += 1
    return {"launches": total, "graph_launches": graphed, "attributed_launches": observed}
