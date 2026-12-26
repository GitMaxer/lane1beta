"""Compare scalar and fused masked quantiles at native sampling budget."""
import json
import platform
import torch
from ziwago.core.synapse import bounded_masked_quantile, bounded_masked_quantiles
from ziwago.organism.performance_observatory import benchmark_operation


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(42)
    rows = []
    for side in (512, 2048):
        weights = torch.randn(side, side, generator=rng)
        for density in (.01, .1, .5, 1.):
            mask = torch.rand(side, side, generator=rng) < density
            for layout, w, m in (("contiguous", weights, mask),
                                 ("transpose", weights.T, mask.T)):
                qs = (.75, .90)
                a = lambda: tuple(bounded_masked_quantile(w, m, q) for q in qs)
                b = lambda: bounded_masked_quantiles(w, m, qs)
                if a() != b():
                    raise RuntimeError("Fused threshold mismatch")
                ref = benchmark_operation(a, warmup=2, iterations=10)
                fused = benchmark_operation(b, warmup=2, iterations=10)
                rows.append(dict(side=side, density=density, layout=layout,
                                 reference=ref, candidate=fused,
                                 median_speedup=ref["median_ms"]/fused["median_ms"]))
    print(json.dumps(dict(torch=torch.__version__, platform=platform.platform(),
                          threads=1, seed=42, budget=250000, results=rows), indent=2))


if __name__ == "__main__":
    main()
