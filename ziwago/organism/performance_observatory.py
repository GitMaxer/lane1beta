"""Opt-in operation benchmark; never used in the native hot path.

Use disposable workloads. Warmup and measured calls may mutate the workload.
CUDA measurements require exclusive use of the selected device.
"""
import math
import statistics
import time

import torch


def _percentile(samples, fraction):
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def benchmark_operation(operation, *, warmup=3, iterations=20, device="cpu"):
    """Measure synchronous wall latency, including Python and device waits.

    CUDA peak counters are reset after warmup and are device-wide allocator
    statistics, not total VRAM. No causal equivalence is inferred.
    """
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("only CPU and CUDA are supported")
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if cuda and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        operation()
    sync()
    baseline = None
    if cuda:
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(iterations):
        sync()
        start = time.perf_counter_ns()
        operation()
        sync()
        samples.append(time.perf_counter_ns() - start)
    total = sum(samples)
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return {
        "device": str(device), "warmup": warmup, "iterations": iterations,
        "mean_ms": statistics.mean(samples) / 1e6,
        "median_ms": statistics.median(samples) / 1e6,
        "p95_ms": _percentile(samples, .95) / 1e6,
        "p99_ms": _percentile(samples, .99) / 1e6,
        "operations_per_second": iterations * 1e9 / total if total else None,
        "cuda_baseline_allocated_bytes": baseline,
        "cuda_peak_allocated_bytes": peak,
        "cuda_peak_increment_bytes": max(0, peak - baseline) if cuda else None,
        "timing_scope": "synchronized_operation_wall_time",
        "diagnosis_only": True, "release_permitted": False,
    }
