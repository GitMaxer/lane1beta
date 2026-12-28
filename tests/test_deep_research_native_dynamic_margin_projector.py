import torch
import pytest
from tools.probes.deep_research.native_dynamic_margin_projector import DynamicMarginTraceProjector
from tools.probes.deep_research.native_split_local_projector import local_split_delta

def test_two_role_floors_limit_changed_target_and_eos():
    w=torch.tensor([[.1,.2,.3],[.6,.1,.2],[.1,.2,.6]])
    X=torch.tensor([[1.,0.,0.]])
    Z=torch.tensor([[0.,1.,0.],[0.,0.,1.]])
    g=DynamicMarginTraceProjector(w,X,Z,torch.tensor([0,2]),2)
    d,_=g.project(torch.tensor([0.,1.,0.]))
    norm=float(w[:,2].double().norm())*2
    r=g.write(w,d,2,1.,norm)
    assert r["dynamic_limited"] and r["applied_step"]==pytest.approx(.3,abs=1e-6)
    assert g.check(w)["dynamic_role_floor_shortfall"]<=2e-6
    # STOP row has independent floor; reducing EOS there is limited.
    d,_=g.project(torch.tensor([0.,0.,1.]))
    r=g.write(w,d,2,-1.,norm)
    assert r["dynamic_limited"] and r["applied_step"]==pytest.approx(.3,abs=1e-6)
    cert=g.check(w);assert cert["dynamic_rows"]==2 and cert["dynamic_role_floor_shortfall"]<=2e-6

def test_already_wrong_margin_not_forced_or_degraded():
    w=torch.tensor([[.1,.2,.3],[.1,.5,.4],[.1,.2,.3]])
    g=DynamicMarginTraceProjector(w,torch.tensor([[1.,0.,0.]]),torch.tensor([[0.,1.,0.]]),torch.tensor([0]),2)
    d,_=g.project(torch.tensor([0.,1.,0.]))
    assert g.dynamic_limit(2,d,1.)==0.
    assert g.dynamic_limit(1,d,1.)==0.
    assert g.dynamic_limit(0,d,1.)==1.

def test_guarded_waterfill_keeps_exact_static_and_dynamic_margin():
    w=torch.tensor([[.1,.2,.3,.2],[.1,1.,.99,.1],[.6,.3,.2,.5]])
    x=torch.tensor([1.,1.,0.]);X=torch.tensor([[1.,0.,0.]])
    # Old CONTINUE row target 1 and STOP row EOS 3; distinct from new target 0.
    Z=torch.tensor([[0.,1.,0.],[0.,0.,1.]]);old=w.clone()
    g=DynamicMarginTraceProjector(w,X,Z,torch.tensor([1,3]),3)
    r=local_split_delta(w,x,x@w,0,3,gain=.4,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="waterfill")
    assert r["multi_plan"]["dynamic_caps_tightened"]>=1
    assert torch.equal(w[0],old[0])
    cert=g.check(w);assert max(cert["dynamic_content_floor_shortfall"],cert["dynamic_role_floor_shortfall"])<=2e-6
