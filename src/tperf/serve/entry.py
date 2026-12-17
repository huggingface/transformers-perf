"""Start the transformers CLI (`transformers serve ...`) so that py-spy can attach to it without root.

    python -m tperf.serve.entry serve <model> [options]     (the same arguments as `transformers ...`)

On Linux with Yama's ptrace_scope=1 (Ubuntu's default) a process may only be traced by its ancestors; tperf.serve.bench
starts py-spy beside the server, not above it. PR_SET_PTRACER_ANY lets any process of the same user attach, for this
process only. Elsewhere (macOS, other kernels) this does nothing and the CLI starts as usual.

Since huggingface/transformers#50927 the server runs the model in a process of its own, named "model", which it starts
with multiprocessing's spawn. Spawn imports the parent's main module in the child before anything else, as
`__mp_main__`: this module, which then allows tracing there too (py-spy --subprocesses) and, with TPERF_RECORD=gpu|host
and TPERF_RECORD_DIR=<dir> in the environment (`tperf.serve.bench --record`), starts that memory recorder in the model's
process (tperf.memory.record.start_watched). With a transformers from before that change, which runs the model in the
server's own process, the recorder starts there.
"""

import os
import sys


PR_SET_PTRACER = 0x59616D61
PR_SET_PTRACER_ANY = -1
MODEL_PROCESS = "model"  # the name transformers gives the model's process (EngineClient.start_process)


def allow_tracing() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_PTRACER, ctypes.c_ulong(PR_SET_PTRACER_ANY), 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def record_here(process: str) -> None:
    """Start the recorder TPERF_RECORD asks for, if any, in this process."""
    from tperf.memory.record import ENV_DIR, ENV_RECORD, start_watched

    kind = os.environ.get(ENV_RECORD)
    if kind:
        start_watched(kind, os.environ[ENV_DIR], process=process)


def model_in_child() -> bool:
    """Whether this transformers runs the model in a process of its own (huggingface/transformers#50927)."""
    try:
        from transformers.cli.serving.model_manager import EngineClient
    except ImportError:
        return False
    return hasattr(EngineClient, "start_process")


def main(argv: list[str] | None = None) -> None:
    allow_tracing()
    sys.argv = ["transformers", *(sys.argv[1:] if argv is None else argv)]
    from transformers.cli.transformers import main as transformers_main

    if not model_in_child():
        record_here("server")
    transformers_main()


def spawned() -> None:
    """In a process the server spawned (this module imported as `__mp_main__`)."""
    import multiprocessing

    allow_tracing()
    if multiprocessing.current_process().name == MODEL_PROCESS:
        record_here(MODEL_PROCESS)


if __name__ == "__main__":
    main()
elif __name__ == "__mp_main__":
    spawned()
