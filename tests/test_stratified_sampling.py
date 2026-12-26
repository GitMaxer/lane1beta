import pytest
import torch

from ziwago.core.stratified_sampling import stratified_active_sample


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("budget", [1, 7, 100])
def test_sample_contract(transpose, budget):
    values = torch.arange(80, dtype=torch.float32).reshape(8, 10)
    mask = values.remainder(3) == 1
    if transpose:
        values, mask = values.T, mask.T
    before = torch.get_rng_state().clone()
    a = stratified_active_sample(values, mask, budget=budget)
    b = stratified_active_sample(values, mask, budget=budget)
    assert torch.equal(a, b)
    assert torch.equal(before, torch.get_rng_state())
    assert a.numel() == min(budget, int(mask.sum()))
    assert a.unique().numel() == a.numel()
    assert torch.isin(a, values[mask]).all()
    if budget >= int(mask.sum()):
        assert torch.equal(a, values[mask])


def test_periodic_mask():
    values = torch.arange(1024, dtype=torch.float32)
    mask = values.remainder(4) == 1
    sample = stratified_active_sample(values, mask, budget=16)
    assert sample.numel() == 16
    assert (sample.remainder(4) == 1).all()
    assert sample.min() < 64
    assert sample.max() >= 960


def test_empty():
    assert stratified_active_sample(torch.ones(8), torch.zeros(8), budget=2).numel() == 0


@pytest.mark.parametrize("budget", [0, -1, True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        stratified_active_sample(torch.ones(8), torch.ones(8), budget=budget)
