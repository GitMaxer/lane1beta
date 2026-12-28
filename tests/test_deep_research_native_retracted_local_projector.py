import torch
import pytest
from tools.probes.deep_research.native_orthogonal_local_projector import OrthogonalTraceProjector
from tools.probes.deep_research.native_retracted_local_projector import RetractedTraceProjector
from tools.probes.deep_research.native_split_local_projector import local_split_delta

def test_saturated_direction_reallocates_freedom_without_raising_radius():
    X=torch.tensor([[1.,0.,0.]])
    w=torch.tensor([[3.,.2,.1],[4.,.1,.2],[0.,.3,.4]])
    old=w.clone();x=torch.tensor([1.,0.,1.])
    radius=float(w[:,0].double().norm())
    clipped=OrthogonalTraceProjector(w.clone(),X)
    rotated=RetractedTraceProjector(w,X)
    d,_=rotated.project(x)
    w0=old.clone();rc=clipped.write(w0,d,0,.2,radius)
    rr=rotated.write(w,d,0,.2,radius)
    assert rc["norm_limited"] and not rc["changed"]
    assert rr["norm_limited"] and rr["changed"]
    assert w[2,0]>old[2,0] and w[:,0].double().norm()<=radius+1e-6
    assert torch.equal(w[0],old[0]) and torch.equal(w[:,1:],old[:,1:])
    assert rotated.check(w)["full_old_score_max_abs_drift"]==0.

def test_support_exact_endpoint_and_two_column_margin():
    X=torch.tensor([[1.,0.,0.]])
    w=torch.tensor([[.5,.1,.7],[.3,.5,.1],[.3,.1,.5]])
    g=RetractedTraceProjector(w,X);x=torch.tensor([2.,1.,-2.]);d,_=g.project(x)
    norms=w.double().norm(dim=0)
    bounds=[g.score_bounds(w,x,d,c,float(norms[c])*1.25) for c in (0,2)]
    for c,b in zip((0,2),bounds):
        p=g.anchor_parallel(w,c)
        assert float(x.double()@(p+b["free_radius"]*d/d.norm()))==pytest.approx(b["upper"],abs=1e-8)
        assert float(x.double()@(p-b["free_radius"]*d/d.norm()))==pytest.approx(b["lower"],abs=1e-8)
    r=local_split_delta(w,x,x@w,0,2,gain=.2,anchor_norms=norms,orthogonal=g,audit_support=True)
    b=r["attainable_support"]
    assert b["continue_margin_upper"]==pytest.approx(bounds[0]["upper"]-bounds[1]["lower"])
    assert g.check(w)["full_old_score_max_abs_drift"]<=2e-6

def test_nonorthogonal_direction_rejected_without_write():
    w=torch.tensor([[.5,.1,.7],[.3,.5,.1],[.3,.1,.5]])
    old=w.clone();g=RetractedTraceProjector(w,torch.tensor([[1.,0.,0.]]))
    with pytest.raises(ValueError,match="not in free space"):
        g.write(w,torch.tensor([1.,0.,1.],dtype=torch.float64),0,.1,2.)
    assert torch.equal(old,w)

def test_repeated_retractions_preserve_original_scores_and_bound():
    torch.manual_seed(623)
    X=torch.randn(4,12);w=torch.randn(12,5)*.1
    old=w.clone();g=RetractedTraceProjector(w,X)
    rad=float(w[:,0].double().norm())*1.25
    for _ in range(50):
        x=torch.randn(12);d,r=g.project(x)
        assert not r["degenerate"]
        g.write(w,d,0,.2,rad)
        assert float(w[:,0].double().norm())<=rad+1e-6
    assert torch.equal(w[:,1:],old[:,1:])
    assert g.check(w)["full_old_score_max_abs_drift"]<=2e-6
