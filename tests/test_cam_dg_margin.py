import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_dg_margin import basis,margin_update,dg_margin_trial


def test_margin_nullspace_and_cap():
    g=torch.Generator().manual_seed(7)
    W=torch.randn(8,16,generator=g);t=torch.zeros(8)
    old=torch.randn(4,16,generator=g,dtype=torch.float64);Q=basis(old)
    e=torch.randn(16,generator=g)
    scores=e@W.T;target=(int(scores.argmin()),)
    new,r=margin_update(W,t,e,target,Q)
    assert r["row_norm"]<=.200001 and r["post_pair_gap"]>r["pre_gap"]
    assert float(((new-W).double()@old.T).abs().max())<2e-6
    assert int(((new-W).abs().sum(1)>0).sum())==2


def test_full_span_rejects_update():
    W=torch.randn(8,8,generator=torch.Generator().manual_seed(8))
    new,r=margin_update(W,torch.zeros(8),torch.ones(8),(0,),torch.eye(8,dtype=torch.float64))
    assert torch.equal(W,new) and r["row_norm"]==0


def run(mode):
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    x=torch.randn(6,32,generator=torch.Generator().manual_seed(123))
    xs=torch.cat([x,x[2:]+.2*torch.randn(4,32,generator=torch.Generator().manual_seed(51))])
    f=(0,1,2,3,4,5,2,3,4,5)
    schedule=tuple(data_sha256(v) for v in xs)
    with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=runtime_source_sha256(),anchor_sha256=auto_owner_sha(h),disposable=True):
        with dg_margin_trial(h,families=f,start=6,stop=10,mode=mode,disposable=True) as (observe,rows):
            for v in xs:
                h.reset_ca3_sequence();o=h.step(v,ach=.8,adenosine=0.,learn=True);observe(v,o)
    return h,rows


def test_actual_dg_trial_protects_prefix():
    a,ar=run("native");b,br=run("protected")
    assert a.tick_n==b.tick_n==a.n_stored==b.n_stored==10
    assert any(r["update"] and r["update"]["row_norm"]>0 for r in br)
    assert max(r["prefix_score_drift"] for r in br)<2e-5
    assert ar[5]["post_W_sha256"]==br[5]["post_W_sha256"]
    assert data_sha256(a.w_ec_dg)!=data_sha256(b.w_ec_dg)


def test_scope_rejects_without_native_receipt():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    with pytest.raises(ValueError):
        with dg_margin_trial(h,families=(0,1,1),start=2,stop=3,mode="protected",disposable=True):pass
