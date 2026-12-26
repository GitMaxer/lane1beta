import pytest
import torch

from ziwago.organism.performance_observatory import benchmark_operation


def test_cpu_accounting():
    calls = []
    report = benchmark_operation(lambda: calls.append(1), warmup=2, iterations=5)
    assert len(calls) == 7
    assert 0 <= report["median_ms"] <= report["p95_ms"] <= report["p99_ms"]
    assert report["cuda_peak_allocated_bytes"] is None
    assert not report["release_permitted"]


@pytest.mark.parametrize("kwargs", [
    {"warmup": -1}, {"warmup": True}, {"iterations": 0},
    {"iterations": 1.5}, {"device": "meta"},
])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        benchmark_operation(lambda: None, **kwargs)


def test_operation_error_propagates():
    def fail():
        raise RuntimeError("operation failed")
    with pytest.raises(RuntimeError, match="operation failed"):
        benchmark_operation(fail)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_allocation():
    device = torch.device("cuda", torch.cuda.current_device())
    report = benchmark_operation(lambda: torch.ones(1024, device=device),
                                 warmup=1, iterations=3, device=device)
    assert report["cuda_peak_increment_bytes"] >= 4096
    assert report["p95_ms"] >= 0
