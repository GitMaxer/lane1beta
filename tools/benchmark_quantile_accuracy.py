"""Synthetic accuracy study; does not change native plasticity."""
import json
import statistics
import time
import torch
from ziwago.core.synapse import bounded_masked_quantile
from ziwago.core.stratified_sampling import stratified_active_sample


def main():
    torch.set_num_threads(1)
    n = 262144
    rng = torch.Generator().manual_seed(42)
    positions = torch.arange(n)
    masks = {
        "periodic": positions.remainder(4) == 1,
        "random": torch.rand(n, generator=rng) < .25,
        "clustered": (positions < n//8) | (positions >= 7*n//8),
        "dense": torch.ones(n, dtype=torch.bool),
    }
    weights = {
        "gradient": positions.float()/n,
        "normal": torch.randn(n, generator=rng),
        "heavy_tail": torch.randn(n, generator=rng).exp(),
    }
    qs = (.5, .9, .95)
    levels = torch.tensor(qs)
    rows = []
    for mask_name, mask in masks.items():
        for weight_name, values in weights.items():
            exact = torch.quantile(values[mask].abs(), levels)
            for budget in (256, 4096, 250000):
                start = time.perf_counter()
                legacy = torch.tensor([bounded_masked_quantile(values, mask, q, budget) for q in qs])
                legacy_seconds = time.perf_counter()-start
                errors, timings, estimates = [], [], []
                for seed in range(8):
                    start = time.perf_counter()
                    sample = stratified_active_sample(values, mask, budget=budget, seed=seed)
                    estimate = torch.quantile(sample, levels)
                    timings.append(time.perf_counter()-start)
                    errors.append((estimate-exact).abs().tolist())
                    estimates.append(estimate.tolist())
                rows.append(dict(mask=mask_name, weights=weight_name, budget=budget,
                    active_count=int(mask.sum()), exact=exact.tolist(), legacy=legacy.tolist(),
                    legacy_absolute_error=(legacy-exact).abs().tolist(),
                    legacy_seconds=legacy_seconds, stratified_estimates=estimates,
                    stratified_mean_absolute_error=[statistics.mean(e[i] for e in errors) for i in range(len(qs))],
                    stratified_max_absolute_error=[max(e[i] for e in errors) for i in range(len(qs))],
                    stratified_median_seconds=statistics.median(timings)))
    print(json.dumps(dict(scope="synthetic CPU accuracy diagnostic", torch=torch.__version__,
                          quantiles=qs, seeds=list(range(8)), results=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
