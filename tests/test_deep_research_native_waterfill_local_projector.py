import math
import pytest
import torch
from tools.probes.deep_research.native_waterfill_local_projector import minimum_norm,maximum_margin
from tools.probes.deep_research.native_split_local_projector import local_split_delta
from tools.probes.deep_research.native_orthogonal_local_projector import OrthogonalTraceProjector

def test_minimum_norm_waterfill_exact_breakpoint_and_box():
    a,b,n=minimum_norm([3.,2.,.1],10.,[10.]*3)
    assert a==pytest.approx(5/3) and b==pytest.approx([4/3,1/3,0])
    a,b,n=minimum_norm([3.,2.,.1],10.,[.5,10.,10.])
    assert a==pytest.approx(2.5) and b==pytest.approx([.5,0,0])
    assert minimum_norm([3.,2.],1.,[.5,10.]) is None

def test_maximum_margin_respects_joint_gain_and_outside_cap():
    a,b,m=maximum_margin(0.,[1.,.9],.8,1.,.4,.4,[.4,.4],.1)
    assert math.hypot(a,*b)<=.4+1e-12
    assert a<=.4 and all(z<=.4 for z in b)
    assert m==pytest.approx(a-max(1-b[0],.9-b[1],.8))
    assert m>-1
    # Fixed outside rival prevents overclaiming the selected-rival margin.
    a,b,m=maximum_margin(0.,[1.],.95,1.,1.,.1,[1.],.1)
    assert m<=-.85+1e-10

@pytest.mark.parametrize("policy",["fixed_k","waterfill"])
def test_native_multi_plan_same_gain_only_real_rivals_and_exact_trace(policy):
    w=torch.tensor([[.1,.2,.3,.2,.3,.4,.1,.2,.2,.3,.4,.5],
                    [.1,1.,.99,.1,.9,.8,.7,.6,.5,.4,.3,.2],
                    [.1,.1,.2,.3,.1,.1,.1,.1,.1,.1,.1,.1]])
    x=torch.tensor([1.,1.,0.]);X=torch.tensor([[1.,0.,0.]])
    old=w.clone();g=OrthogonalTraceProjector(w,X)
    r=local_split_delta(w,x,x@w,0,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition=policy)
    plan=r["multi_plan"];assert len(plan["selected_rivals"])<=8
    assert set(r["actual_columns"])<=({0,3}|set(plan["selected_rivals"]))
    assert plan["requested_coeff_norm"]<=.2+1e-10
    assert r["content_margin_after"]>r["content_margin_before"]
    assert abs(r["content_margin_after"]-plan["expected_full_margin"])<1e-6
    assert torch.equal(w[0],old[0]) and g.check(w)["full_old_score_max_abs_drift"]==0.

def test_multi_transaction_rolls_back_if_late_selected_write_fails(monkeypatch):
    w=torch.tensor([[.1,.2,.3,.2],[.1,1.,.99,.1],[.1,.1,.2,.3]])
    x=torch.tensor([1.,1.,0.]);old=w.clone();g=OrthogonalTraceProjector(w,torch.tensor([[1.,0.,0.]]));orig=g.write
    def fail(weights,d,c,step,rad):
        if c==2:raise RuntimeError("fixture refusal")
        return orig(weights,d,c,step,rad)
    monkeypatch.setattr(g,"write",fail)
    with pytest.raises(RuntimeError,match="fixture refusal"):
        local_split_delta(w,x,x@w,0,3,gain=.5,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="fixed_k")
    assert torch.equal(old,w) and g.n_writes==0
