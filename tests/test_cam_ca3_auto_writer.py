"""Actual native CA3 local auto-associative alternatives and scalar math."""
import copy
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial,local_delta

def test_storkey_pairwise_local_field_scalar_oracle():
    g=torch.Generator().manual_seed(7);n=8
    A=torch.rand((n,n),generator=g)-.5;W=(A+A.T)*.5;W.fill_diagonal_(0.)
    xi=torch.where(torch.rand(n,generator=g)>.5,1.,-1.)
    actual=local_delta(W,xi,AutoPolicy("storkey"))
    expected=torch.zeros_like(W)
    for i in range(n):
        for j in range(n):
            if i==j:continue
            hi=sum(float(W[i,k]*xi[k]) for k in range(n) if k not in (i,j))
            hj=sum(float(W[j,k]*xi[k]) for k in range(n) if k not in (i,j))
            expected[i,j]=(float(xi[i]*xi[j])-float(xi[i])*hj-hi*float(xi[j]))/n
    assert torch.allclose(actual,expected,atol=2e-7,rtol=0.)
    assert torch.equal(actual,actual.T) and bool((actual.diag()==0).all())

def test_native_auto_writer_matched_real_physical_events():
    h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=128,n_ca3=128,ca3_steps=6),seed=7)
    x=torch.randn(8,64,generator=torch.Generator().manual_seed(7))
    schedule=tuple(data_sha256(v) for v in x);source=runtime_source_sha256()
    native=copy.deepcopy(h)
    for v in x:native.reset_ca3_sequence();native.step(v,ach=.8,adenosine=0.,learn=True)
    observed=None;weights=[]
    for mode in ("native","storkey","margin","logistic"):
        c=copy.deepcopy(h)
        with auto_writer_trial(c,policy=AutoPolicy(mode),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(c),disposable=True) as rows:
            for v in x:c.reset_ca3_sequence();c.step(v,ach=.8,adenosine=0.,learn=True)
        assert c.tick_n==c.n_stored==8
        codes=[r["code_sha256"] for r in rows]
        if observed is None:observed=codes;assert auto_owner_sha(c)==auto_owner_sha(native)
        else:assert codes==observed
        assert torch.equal(c.w_ca3_seq,native.w_ca3_seq) and torch.equal(c.w_ca3_assoc,native.w_ca3_assoc)
        weights.append(data_sha256(c.w_ca3))
    assert len(set(weights))==4
    before=auto_owner_sha(h)
    with pytest.raises(ValueError):
        with auto_writer_trial(h,policy=AutoPolicy(),schedule=schedule,source_sha256=source,anchor_sha256=before,disposable=True):
            h.step(x[0]+1.,ach=.8,adenosine=0.,learn=True)
    assert auto_owner_sha(h)==before
