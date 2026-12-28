import math
import pytest
import torch
from tools.probes.deep_research.native_competitive_local_projector import competitive_steps,rival_support
from tools.probes.deep_research.native_orthogonal_local_projector import OrthogonalTraceProjector
from tools.probes.deep_research.native_split_local_projector import local_split_delta

def test_paired_request_has_equal_joint_budget_and_exact_margin_gain():
    a,b=competitive_steps("paired",10.,2.,.4)
    assert a==-b and math.hypot(a,b)==pytest.approx(.4)
    a,b=competitive_steps("paired",.2,2.,.4)
    assert (a-b)*2==pytest.approx(.2)
    assert competitive_steps("target",1.,2.,.4)==(.4,0.)
    assert competitive_steps("rival",1.,2.,.4)==(0.,-.4)
    assert competitive_steps("paired",1.,0.,.4,degenerate=True)==(0.,0.)

def fixture():
    w=torch.tensor([[.1,.2,.3,.2],[.1,1.,.3,.1],[.1,.1,.2,.3]])
    X=torch.tensor([[1.,0.,0.]])
    x=torch.tensor([1.,1.,0.])
    return w,x,X

@pytest.mark.parametrize("policy,allowed",[("target",{0,3}),("rival",{1,3}),("paired",{0,1,3})])
def test_local_competitive_only_actual_rival_and_exact_old_scores(policy,allowed):
    w,x,X=fixture();old=w.clone();g=OrthogonalTraceProjector(w,X)
    r=local_split_delta(w,x,x@w,0,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition=policy)
    assert r["competitive_rival"]==1 and set(r["actual_columns"])<=allowed
    assert (r["content_margin_after"]>r["content_margin_before"])
    assert torch.equal(w[:,2],old[:,2]) and torch.equal(w[0],old[0])
    assert r["content_displacement_requested"]<=.2+1e-8
    assert g.check(w)["full_old_score_max_abs_drift"]==0.

def test_stop_never_suppresses_content_rival_and_pair_support_contract():
    w,x,X=fixture();g=OrthogonalTraceProjector(w,X)
    r=local_split_delta(w,x,x@w,3,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="paired")
    assert r["competitive_rival"] is None and set(r["actual_columns"])<={3} and r["rival_step"]==0.
    z=rival_support({"upper":1.},{"lower":-.4},.2,1.3)
    assert z["target_only_upper"]<0 and z["paired_upper"]==pytest.approx(1.4)

def test_second_write_failure_rolls_back_first_and_count(monkeypatch):
    w,x,X=fixture();old=w.clone();g=OrthogonalTraceProjector(w,X);original=g.write
    def fail(weights,d,c,step,rad):
        if c==1:raise RuntimeError("fixture refusal")
        return original(weights,d,c,step,rad)
    monkeypatch.setattr(g,"write",fail)
    with pytest.raises(RuntimeError,match="fixture refusal"):
        local_split_delta(w,x,x@w,0,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="paired")
    assert torch.equal(w,old) and g.n_writes==0
