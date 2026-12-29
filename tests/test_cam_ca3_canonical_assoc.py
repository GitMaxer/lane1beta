import copy
import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_canonical_assoc import observed_cue,build_plan,canonical_trial,association_delta


def inputs():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    x=torch.randn(4,32,generator=torch.Generator().manual_seed(74))
    xs=torch.cat([x,x[:2],x[2:]])
    families=(0,1,2,3,0,1,2,3)
    schedule=tuple(data_sha256(v) for v in xs)
    source=runtime_source_sha256()
    actual=[]
    with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True):
        for v in xs:
            h.reset_ca3_sequence();h.step(v,ach=.8,adenosine=0.,learn=True)
            actual.append(observed_cue(h,v))
    return xs,families,schedule,source,tuple(actual)


def test_native_association_mathematics():
    raw=torch.arange(1,9,dtype=torch.float32)
    code=torch.where(raw>4,1.,-1.)
    y=code.flip(0)
    d=association_delta(raw,code,y,"bipolar")
    expected=torch.outer(y,code)/8;expected.fill_diagonal_(0.)
    assert torch.equal(d,expected)
    for mode in ("continuous","centered"):
        z=association_delta(raw,code,y,mode)
        assert bool((z.diag()==0).all()) and float(z.norm())>0


def test_conflicting_physical_code_rejected():
    xs,f,schedule,source,actual=inputs()
    bad=list(f);bad[4]=1  # exact physical repeat of family 0 with conflicting label
    plan=build_plan(actual,tuple(bad),4,8)
    assert plan["entries"][4]["reason"]!="paired"


def test_replayed_actual_observations_and_wrong_control():
    xs,f,schedule,source,actual=inputs()
    plan=build_plan(actual,f,4,8);pin=data_sha256(plan)
    states={}
    for mode in ("native","continuous","wrong_continuous"):
        h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True):
            with canonical_trial(h,plan=plan,expected_sha256=pin,mode=mode,disposable=True) as (observe,receipts):
                for v in xs:
                    h.reset_ca3_sequence();h.step(v,ach=.8,adenosine=0.,learn=True);observe(v)
        assert h.n_stored==h.tick_n==8
        states[mode]=(data_sha256(h.w_ca3),data_sha256(h.w_ca3_assoc),sum(r["delta_sha256"] is not None for r in receipts))
    assert len({v[0] for v in states.values()})==1
    assert len({v[1] for v in states.values()})==3 and states["continuous"][2]==states["wrong_continuous"][2]>0


def test_wrong_pin_rejected_before_learning():
    xs,f,schedule,source,actual=inputs()
    plan=build_plan(actual,f,4,8)
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    with pytest.raises(ValueError):
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True):
            with canonical_trial(h,plan=plan,expected_sha256="0"*64,mode="continuous",disposable=True):pass
    assert h.tick_n==0


def test_duplicate_receipt_and_tampered_association_rejected():
    xs,f,schedule,source,actual=inputs()
    plan=build_plan(actual,f,4,8)
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    with pytest.raises(RuntimeError,match="Incomplete"):
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True):
            with canonical_trial(h,plan=plan,expected_sha256=data_sha256(plan),mode="continuous",disposable=True) as (observe,receipts):
                h.step(xs[0],ach=.8,adenosine=0.,learn=True);observe(xs[0])
                with pytest.raises(ValueError):observe(xs[0])
                h.reset_ca3_sequence();h.step(xs[1],ach=.8,adenosine=0.,learn=True)
                h.w_ca3_assoc[0,1]=.1
                with pytest.raises(ValueError):observe(xs[1])
                assert len(receipts)==1


def test_manifest_tamper_after_scope_rejected():
    xs,f,schedule,source,actual=inputs()
    plan=build_plan(actual,f,4,8);pin=data_sha256(plan)
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=71)
    with pytest.raises(RuntimeError,match="Incomplete"):
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True):
            with canonical_trial(h,plan=plan,expected_sha256=pin,mode="continuous",disposable=True) as (observe,receipts):
                h.step(xs[0],ach=.8,adenosine=0.,learn=True)
                plan["entries"][0]["reason"]="paired"
                with pytest.raises(ValueError,match="Stale"):observe(xs[0])
                assert not receipts
