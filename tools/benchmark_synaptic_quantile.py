"""CPU microbenchmark of legacy versus bounded logical sampling."""
import json
import platform

import torch

from ziwago.core.synapse import bounded_quantile
from ziwago.organism.performance_observatory import benchmark_operation


def legacy(values, q, budget):
    flat = values.detach().reshape(-1)
    if flat.numel() > budget:
        indices = torch.linspace(0, flat.numel() - 1, budget,
                                 dtype=torch.float64, device=flat.device).round().long()
        flat = flat.index_select(0, indices)
    return float(torch.quantile(flat, q).item())


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(42)
    rows = []
    for side in (512, 2048, 4096):
        base = torch.rand((side, side), generator=generator)
        for layout, values in (("contiguous", base), ("transpose", base.T)):
            budget = 4096
            a = lambda: legacy(values, .95, budget)
            b = lambda: bounded_quantile(values, .95, max_samples=budget)
            if a() != b():
                raise RuntimeError("Quantile mismatch")
            reference = benchmark_operation(a, warmup=3, iterations=20)
            candidate = benchmark_operation(b, warmup=3, iterations=20)
            rows.append({"side": side, "layout": layout, "budget": budget,
                         "reference": reference, "candidate": candidate,
                         "median_speedup": reference["median_ms"] / candidate["median_ms"]})
    print(json.dumps({"scope": "CPU synthetic microbenchmark", "torch": torch.__version__,
                      "platform": platform.platform(), "threads": torch.get_num_threads(),
                      "results": rows}, indent=2))


if __name__ == "__main__":
    main()
