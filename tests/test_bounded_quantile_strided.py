import pytest
import torch

from ziwago.core.synapse import bounded_quantile


@pytest.mark.parametrize("layout", ["transpose", "slice", "expand", "permute"])
@pytest.mark.parametrize("budget", [1, 7, 1000])
def test_logical_sampling_parity(layout, budget):
    base = torch.arange(120, dtype=torch.float32).reshape(4, 5, 6)
    values = {
        "transpose": base.transpose(0, 1),
        "slice": base[:, ::2, ::2],
        "expand": base[:1].expand(4, -1, -1),
        "permute": base.permute(2, 0, 1),
    }[layout]
    flat = values.reshape(-1)
    if flat.numel() > budget:
        index = torch.linspace(0, flat.numel() - 1, budget,
                               dtype=torch.float64).round().long()
        flat = flat.index_select(0, index)
    assert bounded_quantile(values, .37, budget) == float(torch.quantile(flat, .37))


def test_invalid_budget():
    with pytest.raises(ValueError):
        bounded_quantile(torch.ones(4), .5, 0)


def test_empty_and_scalar():
    assert bounded_quantile(torch.empty(0), .5, 1) == 0.
    assert bounded_quantile(torch.tensor(3.), .5, 1) == 3.


from ziwago.core.synapse import bounded_masked_quantile


@pytest.mark.parametrize("budget", [1, 7, 100])
@pytest.mark.parametrize("layout", ["transpose", "expand", "contiguous"])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_masked_parity(budget, layout, mask_dtype):
    values = torch.arange(-30, 30, dtype=torch.float32).reshape(6, 10)
    mask = (values.remainder(3) == 1).to(mask_dtype)
    if layout == "transpose":
        values, mask = values.T, mask.T
    elif layout == "expand":
        values, mask = values[:1].expand(6, -1), mask[:1].expand(6, -1)
    flat, active = values.reshape(-1), mask.reshape(-1).bool()
    if int(active.sum()) <= budget:
        sample = flat[active].abs()
    else:
        stride = (flat.numel() + budget - 1) // budget
        idx = torch.arange(0, flat.numel(), stride)[:budget]
        sample = flat[idx].abs()[active[idx]]
        if not sample.numel():
            for start in range(0, flat.numel(), budget):
                local = active[start:start + budget]
                if local.any():
                    sample = flat[start:start + budget][local].abs()
                    break
    expected = bounded_quantile(sample, .37, budget)
    assert bounded_masked_quantile(values, mask, .37, budget) == expected


def test_masked_sparse_fallback():
    values = torch.arange(24, dtype=torch.float32).reshape(4, 6).T
    mask = torch.zeros(24, dtype=torch.bool)
    mask[[1, 3, 5]] = True
    assert bounded_masked_quantile(values, mask, .5, 2) == float(values.reshape(-1)[1])


def test_masked_empty_and_scalar():
    assert bounded_masked_quantile(torch.ones(4), torch.zeros(4), .5, 2) == 0.
    assert bounded_masked_quantile(torch.tensor(-3.), torch.tensor(True), .5, 1) == 3.
    with pytest.raises(ValueError):
        bounded_masked_quantile(torch.ones(4), torch.ones(3), .5, 2)


@pytest.mark.parametrize("budget", [7, 250000])
@pytest.mark.parametrize("density", [0., .01, .5, 1.])
@pytest.mark.parametrize("transpose", [False, True])
def test_fused_masked_quantiles(budget, density, transpose):
    from ziwago.core.synapse import bounded_masked_quantile, bounded_masked_quantiles
    rng = torch.Generator().manual_seed(42)
    values = torch.randn(32, 64, generator=rng)
    mask = torch.rand(32, 64, generator=rng) < density
    if transpose:
        values, mask = values.T, mask.T
    qs = (.95, .05, .90, .95)
    expected = tuple(bounded_masked_quantile(values, mask, q, budget) for q in qs)
    assert bounded_masked_quantiles(values, mask, qs, budget) == expected
