import gc
import json
import logging
import os
import pathlib
import re
import subprocess
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from queue import Queue
from typing import Any

import torch
import tqdm
from datasets import Dataset
from huggingface_hub import HfApi
from tqdm import trange

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    ContinuousBatchingConfig,
    GenerationConfig,
    GenerationMixin,
    is_torch_xpu_available,
)
from transformers.generation.streamers import BaseStreamer
from transformers.utils import is_torch_accelerator_available

from .benchmark_config import BenchmarkConfig
from .data_classes import BenchmarkMetadata, BenchmarkResult, GPURawMetrics, pretty_print_dict
from .hardware_metrics import GPUMonitor
from .memory_metrics import (
    MB,
    device_memory,
    dtypes_string,
    host_memory,
    model_breakdown,
    process_gpu_memory_mb,
    reset_host_peak,
)
from .validation import validate_generation_outputs


try:
    from kernels import Mode, kernelize  # noqa: F401
except ImportError:
    kernelize = None
    Mode = None


DEFAULT_PROMPT = "\n".join([
    "The French Revolution was a period of political and societal change in France that began with the Estates General of 1789 and ended with the Coup of 18 Brumaire on 9 November 1799.",
    "Many of the revolution's ideas are considered fundamental principles of liberal democracy, and its values remain central to modern French political discourse.",
    "It was caused by a combination of social, political, and economic factors which the existing regime proved unable to manage.",
    "Financial crisis and widespread social distress led to the convocation of the Estates General in May 1789, its first meeting since 1614.",
    "The representatives of the Third Estate broke away and re-constituted themselves as a National Assembly in June.",
    "The Storming of the Bastille in Paris on 14 July led to a series of radical measures by the Assembly, including the abolition of feudalism, state control over the Catholic Church in France, and issuing the Declaration of the Rights of Man and of the Citizen.",
    "The next three years were dominated by a struggle for political control.",
    "King Louis XVI's attempted flight to Varennes in June 1791 further discredited the monarchy, and military defeats after the outbreak of the French Revolutionary Wars in April 1792 led to the insurrection of 10 August 1792.",
    "As a result, the monarchy was replaced by the French First Republic in September, followed by the execution of Louis XVI himself in January 1793.",
    "After another revolt in June 1793, the constitution was suspended, and political power passed from the National Convention to the Committee of Public Safety, dominated by radical Jacobins led by Maximilien Robespierre.",
    "About 16,000 people were sentenced by the Revolutionary Tribunal and executed in the Reign of Terror, which ended in July 1794 with the Thermidorian Reaction.",
    "Weakened by external threats and internal opposition, the Committee of Public Safety was replaced in November 1795 by the Directory.",
    "Its instability ended in the coup of 18 Brumaire and the establishment of the Consulate, with Napoleon Bonaparte as First Consul.",
])  # fmt: skip

PUSH_TO_HUB_TOKEN = os.getenv("PUSH_TO_HUB_TOKEN", None)


def compact_json_numeric_arrays(data: dict):
    # Match arrays that contain only numbers (ints/floats), whitespace, commas, and newlines
    pattern = r"\[\s*\n\s*((?:\d+(?:\.\d+)?\s*,\s*)*\d+(?:\.\d+)?)\s*\n\s*\]"

    def replace_numeric_array(match):
        # Get the array content
        content = match.group(1)
        # Remove extra whitespace but keep commas
        compact_content = re.sub(r"\s+", " ", content).strip()
        return f"[{compact_content}]"

    return re.sub(pattern, replace_numeric_array, json.dumps(data, indent=4, default=str), flags=re.DOTALL)


def get_git_revision() -> str:
    """Commit of the transformers checkout being benchmarked (the one `import transformers` resolves to, not this
    repository). Works with a detached HEAD, packed refs and worktrees."""
    import transformers

    base_path = pathlib.Path(transformers.__file__).resolve().parent
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=base_path, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def flush_memory(flush_compile: bool = True) -> None:
    """Flush GPU memory and run garbage collection. If the flush_compile flag is set, we also clear the everything
    related to compile cache."""
    gc.collect()
    # If needed, flush everything related to torch.compile
    if flush_compile:
        # Dynamo resets
        torch._dynamo.reset()
        torch._dynamo.reset_code_caches()
        if hasattr(torch._inductor, "codecache"):
            # Clear FX graph cache
            if hasattr(torch._inductor.codecache, "FxGraphCache"):
                torch._inductor.codecache.FxGraphCache.clear()
            # Clear PyCodeCache
            if hasattr(torch._inductor.codecache, "PyCodeCache"):
                torch._inductor.codecache.PyCodeCache.cache_clear()
            # Clear TritonFuture cache (for async compilation)
            if hasattr(torch._inductor.codecache, "TritonFuture"):
                if hasattr(torch._inductor.codecache.TritonFuture, "_compile_cache"):
                    torch._inductor.codecache.TritonFuture._compile_cache.clear()
    # Clear device cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elif is_torch_xpu_available():
        torch.xpu.empty_cache()
        torch.xpu.synchronize()
    gc.collect()


# tqdm starts a monitor thread that wakes up every 10 seconds, including during measurements
tqdm.tqdm.monitor_interval = 0


class BenchmarkStreamer(BaseStreamer):
    def __init__(self, **kwargs) -> None:
        self.timeout = kwargs.pop("timeout", 10)
        self.timestamps = []
        self.text_queue = Queue()
        self.stop_signal = None

    def put(self, value):
        """Receives tokens and logs the timestamp of the generation."""
        self.timestamps.append(time.perf_counter())
        self.text_queue.put(value)

    def end(self):
        # Stream completion is not a generated token.
        self.text_queue.put(self.stop_signal)

    def __iter__(self):
        return self

    def __next__(self):
        value = self.text_queue.get(timeout=self.timeout)
        if value == self.stop_signal:
            raise StopIteration()
        else:
            return value


class BenchmarkRunner:
    """Main benchmark runner that coordinates benchmark execution."""

    def __init__(
        self,
        logger: logging.Logger,
        output_dir: str | None = None,
        branch_name: str | None = None,
        commit_id: str | None = None,
        commit_message: str | None = None,
    ) -> None:
        # Those stay constant for the whole run
        self.logger = logger
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "benchmark_results")  # not inside the installed package
        self.output_dir = output_dir
        self.branch_name = branch_name
        self.commit_id = get_git_revision() if commit_id is None else commit_id
        self.commit_message = commit_message
        os.makedirs(self.output_dir, exist_ok=True)
        self.profile_dir = None
        # Attributes that are reset for each model
        self._setup_for = ""
        # Attributes that are reset for each run
        self.model: GenerationMixin | None = None
        self.device_type = torch.accelerator.current_accelerator().type if is_torch_accelerator_available() else "cuda"
        self.torch_accelerator_module = getattr(torch, self.device_type, torch.cuda)

    def cleanup(self) -> None:
        del self.model
        self.model = None
        flush_memory()

    @staticmethod
    def _is_primary_process() -> bool:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return True
        return torch.distributed.get_rank() == 0

    def setup_benchmark(self, model_id: str, config: BenchmarkConfig) -> None:
        # Some attributes only need to be set once per model
        if self._setup_for != model_id:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._setup_for = model_id

        # Repeat tokenized text when needed so sequence_length is exact, not just a truncation limit.
        if config.sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        tokenize_start = time.perf_counter()
        self.inputs = self.tokenizer(
            [DEFAULT_PROMPT for _ in range(config.batch_size)],
            return_tensors="pt",
            max_length=config.sequence_length,
            truncation=True,
            return_attention_mask=True,
        )
        self.tokenize_time = time.perf_counter() - tokenize_start
        input_length = self.inputs["input_ids"].shape[-1]
        # tokens the fast (Rust) tokenizer produced, before the repeat-to-length padding below
        self.tokenize_tokens = config.batch_size * input_length
        if input_length == 0:
            raise ValueError("The benchmark prompt tokenized to an empty sequence")
        repeats = (config.sequence_length + input_length - 1) // input_length
        for key, value in self.inputs.items():
            self.inputs[key] = value.repeat(1, repeats)[:, : config.sequence_length]
        self.inputs["use_cache"] = True

        # Prepare generation config
        generation_config_kwargs = {
            "do_sample": False,
            "eos_token_id": -1,
            "max_new_tokens": config.num_tokens_to_generate,
        }

        # Add compile config if found
        if config.compile_config is not None:
            generation_config_kwargs.update(compile_config=config.compile_config)
            # To trigger compile in generate, we need to set the cache to static
            if not config.continuous_batching:
                generation_config_kwargs.update(cache_implementation="static")

        generation_config = GenerationConfig(**generation_config_kwargs)

        # Load model
        self.logger.debug(f"Loading model {model_id} on device {config.device}...")
        dtype = getattr(torch, config.dtype.removeprefix("torch."))
        use_kernels = config.kernelize and kernelize is not None and Mode is not None
        # `distributed_config` and `device_map` are mutually exclusive — TP does its own placement.
        distributed_config = config.distributed_config
        device_map = config.device if distributed_config is None else None
        # Read before and after the timed load, never inside it
        host_before = host_memory()
        peak_reset = reset_host_peak()
        load_start = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation=config.attn_implementation,
            generation_config=generation_config,
            use_kernels=use_kernels,
            device_map=device_map,
            distributed_config=distributed_config,
        )
        self.model = self.model.eval()
        self.torch_accelerator_module.synchronize()
        self.load_time = time.perf_counter() - load_start
        self.load_memory = self._memory_guard(self._load_memory, host_before, peak_reset)
        self.inputs = self.inputs.to(self.model.device)
        self.continuous_batching_config = (
            ContinuousBatchingConfig(allow_block_sharing=False, auto_switch_to_flash=False)
            if config.continuous_batching
            else None
        )
        self.execution_settings = {
            "input_token_lengths": self.inputs["attention_mask"].sum(dim=-1).tolist(),
            "attention_implementation": (
                "paged|eager"
                if config.continuous_batching and self.model.config._attn_implementation == "eager"
                else self.model.config._attn_implementation
            ),
            "dtype": str(self.model.dtype),
            "generation_config": json.loads(self.model.generation_config.to_json_string(use_diff=False)),
            "continuous_batching_config": (
                asdict(self.continuous_batching_config) if self.continuous_batching_config is not None else None
            ),
            "persistent_manager": False if config.continuous_batching else None,
            "manager_warmup": True if config.continuous_batching else None,
        }
        self.logger.info(f"Execution settings: {self.execution_settings}")

    def run_benchmark(self, config: BenchmarkConfig, num_tokens_to_profile: int = 0) -> BenchmarkResult | None:
        """Run a single benchmark with the given model ID and config."""
        with torch.no_grad():
            self.logger.info(f"Running benchmark scenario: {config.name}")
            self.logger.debug(f"Full config: {config.to_dict()}")

            # Startup metrics are read outside the measured generations (timers around whole calls, counters that
            # torch keeps anyway), so collecting them adds no work to the measurements
            startup = {
                "load_time": getattr(self, "load_time", None),
                "tokenize_time": getattr(self, "tokenize_time", None),
                "tokenize_tokens": getattr(self, "tokenize_tokens", None),
                **getattr(self, "load_memory", {}),
            }
            host_peak_reset = reset_host_peak()

            # Quick validation: try one measurement first to see if this scenario works. This first call is the cold
            # start: compilation, CUDA graph capture, kernel loading.
            flush_memory()
            compile_counts = self._compile_counters()
            memory_before = device_memory(self.torch_accelerator_module)
            self._reset_peak_memory()
            e2e_latency = self.time_generate(config, warmup=True)[0]
            if e2e_latency < 0:
                self.logger.warning(f"Skipping config {config.name}: {e2e_latency = }")
                return None
            startup["first_generate_latency"] = e2e_latency
            startup["first_generate_peak_memory_mb"] = self._peak_memory_mb()
            startup.update(self._memory_guard(self._phase_memory, "first_generate", memory_before))
            startup.update(self._compile_counters_since(compile_counts, "first_generate"))

            # Warmup runs
            self.logger.info(f"Warming up with {config.warmup_iterations} iterations...")
            compile_counts = self._compile_counters()
            startup["warmup_latencies"] = [
                self.time_generate(config, warmup=True)[0] for _ in trange(config.warmup_iterations, desc="Warmup")
            ]
            startup.update(self._compile_counters_since(compile_counts, "warmup"))
            self.logger.info("Warmup over.")

            # Measurement runs
            result = BenchmarkResult()
            result.execution_settings = self.execution_settings
            self.logger.info(f"Benchmarking with {config.measurement_iterations} iterations.")
            compile_counts = self._compile_counters()
            memory_before = device_memory(self.torch_accelerator_module)
            self._reset_peak_memory()
            for _ in trange(config.measurement_iterations, desc="Benchmarking"):
                e2e_latency, timestamps, shape_and_decoded_output, gpu_metrics = self.time_generate(
                    config, warmup=False
                )
                result.accumulate(e2e_latency, timestamps, shape_and_decoded_output, gpu_metrics)
            self.logger.info("Benchmarking done. Cleaning up.")
            # Anything compiled here means the measurements were not steady state
            startup.update(self._compile_counters_since(compile_counts, "measurement"))
            startup["measurement_peak_memory_mb"] = self._peak_memory_mb()
            startup.update(self._memory_guard(self._phase_memory, "measurement", memory_before))
            startup.update(self._memory_guard(self._resident_memory, host_peak_reset))
            startup.update(self._memory_guard(self._host_syncs, config))
            if startup["measurement_compiled_graphs"]:
                self.logger.warning(
                    f"{config.name}: {startup['measurement_compiled_graphs']} graph(s) compiled during measurements"
                )
            result.startup = startup

            # Profile if needed
            if num_tokens_to_profile > 0:
                self.profile_generate(num_tokens_to_profile, config.name)

            return result

    def _host_syncs(self, config: BenchmarkConfig) -> dict[str, Any]:
        """Host syncs per generated token, from one more generation after the measurements (not timed): every
        operation that makes the host wait for the GPU, counted by PyTorch's sync debug mode; the benchmark tool's own
        are left out (tperf.memory.device). CUDA and generate() only."""
        if config.continuous_batching or not torch.cuda.is_available():
            return {}
        from tperf.memory.device import SyncRecorder, summarize_syncs

        with SyncRecorder() as recorder:
            self.time_generate(config, warmup=True)
        tokens = config.batch_size * config.num_tokens_to_generate
        return {"host_syncs_per_token": summarize_syncs(recorder.calls, tokens, 1)["per_token"]}

    @staticmethod
    def _compile_counters() -> dict[str, int]:
        """Cumulative torch.compile counters: graphs compiled (first compile and recompiles), graph breaks, and
        FX graph cache hits/misses (a hit reuses a compilation from an earlier process)."""
        from torch._dynamo.utils import counters

        return {
            "compiled_graphs": counters["stats"]["unique_graphs"],
            "graph_breaks": sum(counters["graph_break"].values()),
            "fxgraph_cache_hits": counters["inductor"]["fxgraph_cache_hit"],
            "fxgraph_cache_misses": counters["inductor"]["fxgraph_cache_miss"],
        }

    def _compile_counters_since(self, before: dict[str, int], phase: str) -> dict[str, int]:
        return {f"{phase}_{k}": v - before[k] for k, v in self._compile_counters().items()}

    def _memory_guard(self, func, *args) -> dict[str, Any]:
        """Memory counters are informative: a failure to read one is logged, never fails the scenario."""
        try:
            return func(*args)
        except Exception as e:
            self.logger.warning(f"Could not read memory counters ({func.__name__}): {e!r}")
            return {}

    def _load_memory(self, host_before: dict, peak_reset: bool) -> dict[str, Any]:
        """Host memory and reads of the load, the model's tensors by dtype and module, device memory after it."""
        host = host_memory()
        device = device_memory(self.torch_accelerator_module)
        weights = model_breakdown(self.model)

        def delta(key: str) -> float | None:
            if host.get(key) is None or host_before.get(key) is None:
                return None
            return (host[key] - host_before[key]) / MB

        return {
            "load_host_peak_rss_mb": host.get("rss_peak_mb") if peak_reset else None,
            "load_host_rss_anon_mb": host.get("rss_anon_mb"),
            "load_host_rss_file_mb": host.get("rss_file_mb"),
            "load_disk_read_mb": delta("read_bytes"),
            "load_file_read_mb": delta("rchar"),
            "load_device_allocated_mb": device.get("allocated_mb"),
            "weights_mb": weights["weights_mb"],
            "weights_buffers_mb": weights["buffers_mb"],
            "weights_dtypes": dtypes_string(weights["by_dtype_mb"]),
            "weights_by_device_mb": weights["by_device_mb"],
            "weights_top_modules_mb": weights["top_modules_mb"],
        }

    def _phase_memory(self, phase: str, before: dict) -> dict[str, Any]:
        """What a phase added on the device: its peak above the memory already held when it started (KV cache,
        activations, workspaces: the model's weights excluded), the allocator's peak reserve, and its retries."""
        after = device_memory(self.torch_accelerator_module)
        if not after or not before:
            return {}
        return {
            f"{phase}_working_set_mb": after["peak_allocated_mb"] - before["allocated_mb"],
            f"{phase}_peak_reserved_mb": after["peak_reserved_mb"],
            f"{phase}_alloc_retries": after["alloc_retries"] - before["alloc_retries"],
        }

    def _resident_memory(self, host_peak_reset: bool) -> dict[str, Any]:
        """After the measurements (the allocator's cache emptied): what NVML charges this process, and the part the
        caching allocator does not account for (CUDA context, library workspaces, other allocators); host peak RSS
        over the generations."""
        out: dict[str, Any] = {}
        host = host_memory()
        out["generate_host_peak_rss_mb"] = host.get("rss_peak_mb") if host_peak_reset else None
        if self.device_type == "cuda":
            process = process_gpu_memory_mb(torch.cuda.current_device())
            reserved = device_memory(self.torch_accelerator_module).get("reserved_mb")
            out["process_gpu_mb"] = process
            out["non_torch_gpu_mb"] = process - reserved if process is not None and reserved is not None else None
        return out

    def _reset_peak_memory(self) -> None:
        if hasattr(self.torch_accelerator_module, "reset_peak_memory_stats"):
            self.torch_accelerator_module.reset_peak_memory_stats()

    def _peak_memory_mb(self) -> float | None:
        """Peak memory allocated by torch since the last reset (the allocator tracks it anyway)."""
        if hasattr(self.torch_accelerator_module, "max_memory_allocated"):
            return self.torch_accelerator_module.max_memory_allocated() / 1024**2
        return None

    def time_generate(
        self, config: BenchmarkConfig, warmup: bool
    ) -> tuple[float, list[list[float]], str, GPURawMetrics | None]:
        # Prepare gpu monitoring if needed
        if config.gpu_monitoring and not warmup:
            gpu_monitor = GPUMonitor(logger=self.logger)
            gpu_monitor.start()
        else:
            gpu_monitor = None

        # Generate and time. The garbage collector is paused so a collection cannot land inside the measurement (memory
        # was flushed just before), and the device is synchronized before the end time is taken.
        if config.continuous_batching:
            inputs = self.inputs["input_ids"].tolist()
        else:
            streamer = BenchmarkStreamer()
        gc.collect()
        gc.disable()
        try:
            wall_time_0 = time.perf_counter()
            if config.continuous_batching:
                outputs = self.model.generate_batch(
                    inputs,
                    continuous_batching_config=self.continuous_batching_config,
                    record_timestamps=True,
                    persistent_manager=False,
                    warmup=True,
                )
            else:
                outputs = self.model.generate(**self.inputs, streamer=streamer)
            self.torch_accelerator_module.synchronize()
            wall_time_1 = time.perf_counter()
        finally:
            gc.enable()
            gpu_metrics = gpu_monitor.stop_and_collect() if gpu_monitor is not None else None

        # Retrieve timestamps and results in a way that allows similar post-processing
        input_tokens = self.inputs["input_ids"].size(-1)
        if config.continuous_batching:
            validate_generation_outputs(outputs, inputs)
            timestamps = [output.timestamps[:] for output in outputs.values()]
            results = torch.tensor([output.generated_tokens[:] for output in outputs.values()])
        else:
            timestamps = [streamer.timestamps[1:]]  # skip the first timestamp because it's the input tokens
            results = outputs[:, input_tokens:]
        outputs = None
        flush_memory(flush_compile=False)

        # Check if generation had the right number of tokens
        if results.size(0) != config.batch_size:
            raise RuntimeError(f"Generated {results.size(0)} sequences, expected {config.batch_size}")
        if results.size(-1) != config.num_tokens_to_generate:
            raise RuntimeError(f"Generated {results.size(-1)} tokens, expected {config.num_tokens_to_generate}")

        # Decode outputs
        decoded_output = self.tokenizer.decode(results[0], skip_special_tokens=True)
        shape_and_decoded_output = f"{tuple(results.shape)} | {decoded_output}"

        # Compute metrics
        e2e_latency = wall_time_1 - wall_time_0
        # Subtract in Python precision so large absolute clock values retain token timing differences.
        timestamps = [[timestamp - wall_time_0 for timestamp in request] for request in timestamps]
        self.logger.info(
            f"Time generate done in {e2e_latency:.2f} seconds. Memory usage: {self.torch_accelerator_module.memory_allocated() / 1024**2:.2f} MB"
        )
        return e2e_latency, timestamps, shape_and_decoded_output, gpu_metrics

    def profile_generate(self, num_tokens_to_profile: int, config_name: str) -> None:
        """Profile the latency of a call to model.generate() with the given (inputs) and (max_new_tokens)."""
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device_type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        elif self.device_type == "xpu":
            activities.append(torch.profiler.ProfilerActivity.XPU)

        profiler = torch.profiler.profile(
            activities=activities,
            record_shapes=True,
        )
        with profiler as prof:
            _ = self.model.generate(
                **self.inputs,
                max_new_tokens=num_tokens_to_profile,
            )
        if self.profile_dir is None:
            self.profile_dir = self.output_dir + "_profiles"
            os.makedirs(self.profile_dir, exist_ok=True)
        prof.export_chrome_trace(f"{self.profile_dir}/{config_name}.json")

    # CB warmup buffers are later mutated by a background thread outside inference mode.
    @torch.no_grad()
    def run_benchmarks(
        self,
        model_id: str,
        benchmark_configs: list[BenchmarkConfig],
        num_tokens_to_profile: int = 0,
        pretty_print_summary: bool = True,
        summarized: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Run multiple benchmarks for the given model ID and list of benchmark configs."""
        all_results = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        start_time = time.perf_counter()

        n_configs = len(benchmark_configs)
        for i, config in enumerate(benchmark_configs):
            # Skip if already run
            if config.hash in all_results:
                self.logger.info(f"Skipping duplicate config {config.name} for model {model_id} ({i + 1}/{n_configs})")
                continue

            # Otherwise, run the benchmark
            self.logger.info(
                f"Running benchmark of model {model_id} with scenario: {config.name} ({i + 1}/{n_configs})"
            )

            # Launch benchmark in a try/except block to avoid stopping the whole run if one benchmark fails
            error = None
            try:
                self.setup_benchmark(model_id, config)
                result = self.run_benchmark(config, num_tokens_to_profile)
                if result is None or not result.e2e_latency:
                    raise RuntimeError("Scenario produced no measurements")
            except Exception as e:
                self.logger.error(f"Error running with scenario: {config.name}:\n{repr(e)}")
                result = None
                error = repr(e)

            # Memoize
            all_results[config.hash] = {
                "metadata": BenchmarkMetadata(
                    model_id=model_id,
                    branch_name=self.branch_name,
                    commit_id=self.commit_id,
                    commit_message=self.commit_message,
                    success=result is not None,
                    error=error,
                ),
                "measurements": result if result is not None else BenchmarkResult(),
                "config": config,
            }

            # Cleanup model and save results
            self.cleanup()
            self.save_results(model_id, all_results, timestamp=timestamp, summarized=summarized)

        if not any(result["metadata"].success for result in all_results.values()):
            raise RuntimeError("No benchmark was run successfully")

        if pretty_print_summary:
            if not self._is_primary_process():
                return (timestamp, all_results)
            print()
            print("=" * 100)
            print(f"Finished benchmarks in {time.perf_counter() - start_time:.2f} seconds")
            print(f"Total number of benchmarks: {len(all_results)}")
            print("First run metadata:")
            first_key = list(all_results.keys())[0]
            first_metadata = all_results[first_key]["metadata"].to_dict()
            hardware_info = first_metadata.pop("hardware_info")
            pretty_print_dict(first_metadata | hardware_info, tabs=1)
            for result in all_results.values():
                print("=" * 100)
                print(f"Config: {result['config'].infer_name(compact=False)}\n")
                if not result["metadata"].success:
                    print(f"FAILED: {result['metadata'].error}")
                    continue
                result["measurements"].pprint(
                    batch_size=result["config"].batch_size,
                    num_generated_tokens=result["config"].num_tokens_to_generate,
                    tabs=1,
                )
            print("=" * 100)

        return (timestamp, all_results)

    def save_results(self, model_name: str, results: dict, timestamp: str = "", summarized: bool = True) -> str:
        """Save benchmark results to JSON file."""
        if not self._is_primary_process():
            return ""
        # Create model-specific subdirectory
        model_name = model_name.replace("/", "_")
        model_dir = os.path.join(self.output_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        # Create filename with timestamp
        timestamp = timestamp if timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name}_benchmark_{timestamp}.json"
        filepath = os.path.join(model_dir, filename)

        # Convert results to dict
        converted_results = {}
        for cfg_hash in results.keys():
            converted_results[cfg_hash] = {
                "metadata": results[cfg_hash]["metadata"].to_dict(),
                "measurements": results[cfg_hash]["measurements"].to_dict(summarized=summarized),
                "config": results[cfg_hash]["config"].to_dict(),
            }

        # Save to JSON file
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(compact_json_numeric_arrays(converted_results))

        self.logger.info(f"Results saved to {filepath}")
        return filepath

    def push_results_to_hub(self, dataset_id: str, results: dict[Any, Any], timestamp: str) -> None:
        if PUSH_TO_HUB_TOKEN is None:
            raise ValueError(
                "PUSH_TO_HUB_TOKEN is not set, cannot push results to the Hub. When setting dataset_id, please also set the PUSH_TO_HUB_TOKEN environment variable."
            )

        api = HfApi()
        n_results = len(results)
        for summarized in [False, True]:
            self.logger.info(f"Pushing {n_results} results to: {dataset_id} with {summarized = }")
            rows = []
            for cfg_hash, entry in results.items():
                row = {
                    "benchmark_config_hash": cfg_hash,
                    "config": entry["config"].to_dict(),
                    "measurements": entry["measurements"].to_dict(summarized=summarized),
                    "metadata": entry["metadata"].to_dict(),
                }
                rows.append(row)

            ds = Dataset.from_list(rows)
            with tempfile.TemporaryDirectory() as tmp:
                file_name = "summarized_results" if summarized else "full_results"
                jsonl_path = os.path.join(tmp, f"{file_name}.jsonl")
                with open(jsonl_path, "w", encoding="utf-8") as f:
                    json_lines = []
                    for ex in ds:
                        json_lines.append(json.dumps(ex, ensure_ascii=False))
                    f.write("\n".join(json_lines))

                # NOTE: we expect the repository to already exist
                timestamp = timestamp if timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
                file_name = file_name + "/" + f"benchmark_run_{timestamp}.jsonl"
                api.upload_file(
                    path_or_fileobj=jsonl_path,
                    path_in_repo=file_name,
                    repo_id=dataset_id,
                    repo_type="dataset",
                    token=PUSH_TO_HUB_TOKEN,
                )
                self.logger.info(f"Successfully uploaded results to: {dataset_id} with {summarized = }")
