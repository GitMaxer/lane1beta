"""Independent Wave32 comparisons against pre-integration arithmetic."""
from copy import deepcopy
import math
import pytest
import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.core.synapse import (
    bounded_quantile, bounded_masked_quantile, bounded_masked_quantiles,
    GenesisSynapse, SCAFFOLD_HARD,
)
from ziwago.config import USSynapseCfg
from ziwago.organism.trainer_handoff import data_sha256


def legacy_quantile(values, q, budget):
    flat = values.detach().reshape(-1)
    if not flat.numel():
        return 0.
    if flat.numel() > budget:
        idx = torch.linspace(0, flat.numel()-1, budget,
                             dtype=torch.float64, device=flat.device).round().long()
        flat = flat.index_select(0, idx)
    return float(torch.quantile(flat, q))


def legacy_masked(values, mask, q, budget):
    flat, active = values.detach().reshape(-1), mask.detach().reshape(-1).bool()
    count = int(active.sum())
    if not count:
        return 0.
    if count <= budget:
        sample = flat[active].abs()
    else:
        stride = max(1, math.ceil(flat.numel()/budget))
        idx = torch.arange(0, flat.numel(), stride, device=flat.device)[:budget]
        sample = flat.index_select(0, idx).abs()[active.index_select(0, idx)]
        if not sample.numel():
            for i in range(0, flat.numel(), budget):
                local = active[i:i+budget]
                if bool(local.any()):
                    sample = flat[i:i+budget][local].abs()
                    break
    return legacy_quantile(sample, q, budget)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layout", ["native", "transpose", "slice", "expand"])
def test_masked_and_unmasked_exact_original_oracle(dtype, layout):
    rng = torch.Generator().manual_seed(1709)
    x = torch.randn(19, 23, dtype=dtype, generator=rng)
    mask = torch.rand(19,23,generator=rng) < .31
    if layout == "transpose": x, mask = x.T, mask.T
    if layout == "slice": x, mask = x[::2,::2], mask[::2,::2]
    if layout == "expand": x, mask = x[:1].expand(19,-1), mask[:1].expand(19,-1)
    qs = (0., .05, .37, .9, .95, 1.)
    for budget in (1, 3, 7, 64, 250000):
        for m in (mask, mask.float(), torch.zeros_like(mask), torch.ones_like(mask)):
            expect = tuple(legacy_masked(x, m, q, budget) for q in qs)
            assert tuple(bounded_masked_quantile(x,m,q,budget) for q in qs) == expect
            assert bounded_masked_quantiles(x,m,qs,budget) == expect
        assert tuple(bounded_quantile(x,q,budget) for q in qs) == tuple(legacy_quantile(x,q,budget) for q in qs)


def test_native_pinned_scaffold_unchanged():
    syn = GenesisSynapse(23, 19, USSynapseCfg())
    rng = torch.Generator().manual_seed(8)
    syn.w_slow.copy_(torch.rand(syn.w_slow.shape, generator=rng))
    syn.mask.copy_(torch.rand(syn.mask.shape,generator=rng)<.7)
    before = syn.scaffold_state.clone()
    t = legacy_masked(syn.w_slow, syn.mask, .15, 250000)
    expected = syn.mask & (syn.w_slow.abs() >= t)
    syn.pin_top_block_sparse_lanes(.15)
    assert torch.equal(syn.pinned_block_mask, expected)
    assert torch.equal(syn.scaffold_state,torch.where(expected,torch.full_like(before,SCAFFOLD_HARD),before))


FIELDS=("no","h2s","ecb_field","attract_dur","last_eject")
def vsha(v):
    return data_sha256({k:getattr(v,k) for k in FIELDS})


@pytest.mark.parametrize("batch", [1,3])
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
def test_same_cpu_trajectory_packed_validation_emulation(batch,dtype,monkeypatch):
    # Test the CUDA branch's arithmetic and admissions on CPU, not actual GPU performance.
    ref = VolumeTransmission(32,radius=2)
    cand = deepcopy(ref)
    monkeypatch.setattr(cand,"_use_packed_checks",lambda _:True)
    g=torch.Generator().manual_seed(42)
    for i, dt in enumerate((1., 5., 200., .5, 400., 1., 10.)*4):
        ca=torch.rand(batch,32,dtype=dtype,generator=g)
        if i%3==0: ca*=.25
        sp=(torch.rand(batch,32,generator=g)>.3).to(dtype)
        if i%5==0: sp.fill_(1)
        ref.step(ca,sp,dt)
        cand.step(ca,sp,dt)
        assert vsha(ref)==vsha(cand)


@pytest.mark.parametrize("packed", [False,True])
def test_atomic_computed_overflow_even_with_packed_predicates(packed,monkeypatch):
    v=VolumeTransmission(8)
    monkeypatch.setattr(v,"_use_packed_checks",lambda _:packed)
    saved=vsha(v)
    with pytest.raises(ValueError,match="nonfinite field"):
        v.step(torch.full((3,8),3e38),torch.zeros((3,8)),1000.)
    assert vsha(v)==saved
    assert v.no.ndim==1


def test_packed_invalid_state_and_input_admission_before_commit(monkeypatch):
    v=VolumeTransmission(8)
    monkeypatch.setattr(v,"_use_packed_checks",lambda _:True)
    v.last_eject[0]=1.01
    saved=vsha(v)
    with pytest.raises(ValueError,match="last_eject"):
        v.step(torch.ones(3,8),torch.zeros(3,8))
    assert vsha(v)==saved
    with pytest.raises(ValueError,match="spikes"):
        v.step(torch.ones(3,8),torch.full((3,8),2.))
    assert vsha(v)==saved
