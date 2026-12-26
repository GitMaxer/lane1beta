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
