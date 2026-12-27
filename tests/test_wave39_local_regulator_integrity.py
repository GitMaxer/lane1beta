"""Finite local-protection ledgers; no external trainer or G3 fixture."""
import copy
import math

import pytest
import torch

from ziwago.learning.local_fisher import SparseFisherAnchor
from ziwago.learning.mca import MetaplasticSusceptibility


@pytest.mark.parametrize("dtype, magnitude", [(torch.float32, 1e20),
                                              (torch.float64, 1e200)])
def test_mca_large_finite_contact_relaxes_to_finite_limit(dtype, magnitude):
    module = MetaplasticSusceptibility(tau_m=1.0)
    module.observe(torch.tensor([[magnitude]], dtype=dtype),
                   torch.tensor([1.0], dtype=dtype), torch.tensor([0.5], dtype=dtype),
                   [0], 0, dt=1.0)
    assert module.m[(0, 0)] == pytest.approx(-math.expm1(-1.0))
    assert 0.0 <= module.m[(0, 0)] <= 1.0


def test_mca_underflow_retains_nonzero_activity():
    module = MetaplasticSusceptibility(tau_m=1.0, half_sat=1e-45)
    w = torch.tensor([[1e-25]])
    module.observe(w, torch.ones(1), torch.ones(1), [0], 0, dt=1.0)
    q = float(w[0, 0])**2
    assert module.m[(0, 0)] == pytest.approx(q/(q+1e-45)*(-math.expm1(-1)), rel=1e-6)


def test_mca_manual_impulses_budget_and_atomic_bad_receipt():
    module = MetaplasticSusceptibility(max_entries=1)
    assert module.spike_kick([(0, 0), (0, 1), (0, 2)], 0.5) == 3
    assert len(module.m) == 1
    assert module.manual_kicks == 3 and module.evicted_entries == 2
    before = copy.deepcopy(module.export_state_dict())
    with pytest.raises(ValueError):
        module.spike_kick([(0, 3), (0, -1)], 0.2)
    assert before == module.export_state_dict()


def test_fisher_overflow_rejects_before_persistent_write():
    module = SparseFisherAnchor()
    module.observe(torch.ones(1, 1), torch.ones(1), torch.ones(1), 1.0, [0], 0)
    before = copy.deepcopy(module.export_state_dict())
    with pytest.raises(ValueError, match="overflow"):
        module.observe(torch.ones(1, 1), torch.tensor([1e20]), torch.ones(1), 1e20, [0], 0)
    assert before == module.export_state_dict()


@pytest.mark.parametrize("field,value", [
    ("fisher", [[0, 0, float("inf")]]),
    ("fisher", [[0, 0, -1.0]]),
    ("fisher", [[0, 0, 1.0], [0, 0, 2.0]]),
    ("anchor", [[0, 1, 1.0]]),
    ("anchor", [[0, 0,float("nan")]]),
])
def test_corrupt_fisher_checkpoint_rejected_atomically(field, value):
    module = SparseFisherAnchor()
    module.observe(torch.ones(1, 1), torch.ones(1), torch.ones(1), 1.0, [0], 0)
    before = copy.deepcopy(module.export_state_dict())
    bad = copy.deepcopy(before)
    bad[field] = value
    with pytest.raises(ValueError):
        module.load_state_dict(bad)
    assert module.export_state_dict() == before


@pytest.mark.parametrize("value", [float("nan"), -0.1, 1.1])
def test_corrupt_mca_checkpoint_rejected_atomically(value):
    module = MetaplasticSusceptibility()
    module.spike_kick([(0, 0)], 0.5)
    before = copy.deepcopy(module.export_state_dict())
    bad = copy.deepcopy(before)
    bad["m"][0][2] = value
    with pytest.raises(ValueError):
        module.load_state_dict(bad)
    assert module.export_state_dict() == before

@pytest.mark.parametrize("contiguous", [True, False])
def test_fisher_bad_late_contact_cannot_partially_write_bank(contiguous):
    module = SparseFisherAnchor()
    # Valid finite ledger; second gain exceeds FP64 range.
    module.fisher = {(0, 0): 1.0, (1, 0): 1e308}
    module.anchor = {(0, 0): 0.0, (1, 0): 0.5}
    bank = torch.ones(2, 2)
    if not contiguous:
        bank = bank.T
    before = bank.clone()
    with pytest.raises(ValueError, match="overflow"):
        module.proximal_pull(bank, 10.0, 1.0)
    assert torch.equal(bank, before)


def test_fisher_excessive_finite_strength_rejected():
    module = SparseFisherAnchor()
    module.fisher = {(0, 0): 1.0}
    module.anchor = {(0, 0): 0.0}
    bank = torch.ones(1, 1)
    with pytest.raises(ValueError, match="overflow"):
        module.proximal_pull(bank, 1e200, 1e200)
    assert torch.equal(bank, torch.ones_like(bank))
