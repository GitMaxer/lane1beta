import pytest
import torch
from ziwago.core.adaptive_quantile_budget import assess_quantile_budget


def test_exact_population():
    x = torch.arange(10, dtype=torch.float32)
    r = assess_quantile_budget(x, torch.ones_like(x), budgets=(16,))
    assert r["status"] == "exact_population"
    assert r["recommended_budget"] == 10
    assert not r["release_permitted"]


def test_stable_requires_two_levels():
    x = torch.ones(100)
    r = assess_quantile_budget(x, x, budgets=(4, 8, 16))
    assert r["status"] == "empirically_stable"
    assert r["recommended_budget"] == 8
    assert len(r["history"]) == 2


def test_single_approximate_level_unresolved():
    x = torch.arange(100, dtype=torch.float32)
    r = assess_quantile_budget(x, torch.ones_like(x), budgets=(4,))
    assert r["status"] == "unresolved"
    assert r["recommended_budget"] is None


def test_empty():
    r = assess_quantile_budget(torch.ones(10), torch.zeros(10))
    assert r["status"] == "empty"


@pytest.mark.parametrize("kwargs", [
    {"budgets": (8, 4)}, {"budgets": (0,)}, {"seeds": (1, 1)},
    {"qs": (1.1,)}, {"rtol": -1}, {"atol": float("nan")},
])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        assess_quantile_budget(torch.ones(10), torch.ones(10), **kwargs)
