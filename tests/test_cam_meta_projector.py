"""Actual native event-bound fast/slow local projector metaplasticity."""
import math
import pytest
import torch

from ziwago.research.cam_meta_projector import MetaPolicy,meta_proposal,update_meta_state
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from tools.probes.cam_native_phase34 import meta_wave
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES


def test_factorized_protection_positive_credit_and_uniform_norm():
    x=torch.tensor([1.,2.,3.]);e=torch.tensor([-.2,.7,-.5])
    pre=torch.tensor([.1,.3,1.]);post=torch.tensor([.8,.1,.4])
    a,metrics=meta_proposal(x,e,pre,post,.2,MetaPolicy("factorized"))
    u,control=meta_proposal(x,e,pre,post,.2,MetaPolicy("uniform"))
    native=torch.outer(x,e)*.2
    assert torch.equal(a[:,1],native[:,1])
    assert (a[:,0].abs()<native[:,0].abs()).all()
    assert a.norm()==pytest.approx(float(u.norm()),rel=1e-6)
    assert not torch.equal(a,u) and metrics["native_requested_norm"]>=metrics["requested_norm"]
    assert control["uniform_scale"]<1.


def test_multiscale_state_uses_real_elapsed_event_ticks():
    state=dict(feature_fast=torch.zeros(3),feature_slow=torch.zeros(3),
               token_fast=torch.zeros(2),token_slow=torch.zeros(2),last_tick=None,count=0)
    p=MetaPolicy("observe",fast_tau=2.,slow_tau=10.)
    a=update_meta_state(state,torch.tensor([1.,0.,0.]),0,4,p)
    b=update_meta_state(state,torch.tensor([0.,1.,0.]),1,10,p)
    assert a["elapsed_ticks"]==1 and b["elapsed_ticks"]==6
    assert b["fast_decay"]==pytest.approx(math.exp(-3.))
    assert state["count"]==2 and state["last_tick"]==10
    assert state["feature_fast"][1]>state["feature_fast"][0]
    with pytest.raises(RuntimeError):update_meta_state(state,torch.ones(3),1,10,p)


def test_native_projector_actual_observed_history_and_new_wave():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();state=c.export_runtime_state();sha=data_sha256(state)
    make,idx=curriculum(c,old[:2],1,"cam_meta_unit_old")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(state,remove_missing_attributes=True)
    pre=meta_wave(c,make,idx,1,sha,source,plan,MetaPolicy("observe"))
    _same_exposure(pilot,pre)
    assert pre["meta"]["rows"] and pre["meta"]["end_count"]==len(pre["meta"]["rows"])
    initial=c.export_runtime_state();anchor=data_sha256(initial)
    make,idx=curriculum(c,old[2:],1,"cam_meta_unit_new")
    pilot,plan=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    assert _identity(c)==anchor
    result=meta_wave(c,make,idx,2,anchor,source,plan,MetaPolicy("factorized"))
    _same_exposure(pilot,result)
    meta=result["meta"]
    assert meta["start_count"]==pre["meta"]["end_count"] and meta["rows"]
    assert meta["end_count"]-meta["start_count"]==len(meta["rows"])
    assert all(r["actual_applied_norm"]<=r["native_requested_norm"]+2e-6 for r in meta["rows"])
    assert any(r["gate_min"]<1 for r in meta["rows"])
