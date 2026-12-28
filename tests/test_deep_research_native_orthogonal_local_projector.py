import torch
import pytest
from tools.probes.deep_research.native_orthogonal_local_projector import OrthogonalTraceProjector
from tools.probes.deep_research.native_split_local_projector import local_split_delta

def test_local_orthogonal_updates_preserve_full_old_raw_scores():
    w=torch.tensor([[.1,.2,.3],[.2,.1,.1],[.1,.4,.2]],dtype=torch.float32)
    old=w.clone();X=torch.tensor([[1.,0.,0.],[2.,0.,0.]])
    read=torch.tensor([1.,1.,0.]);g=OrthogonalTraceProjector(w,X)
    r=local_split_delta(w,read,read@w,2,0,gain=.2,anchor_norms=w.double().norm(dim=0),orthogonal=g)
    assert r["actual_columns"]==[2] or set(r["actual_columns"])=={0,2}
    assert r["orthogonal_geometry"]["rank"]==1
    assert r["orthogonal_geometry"]["residual_fraction"]==pytest.approx(.5)
    assert torch.equal(w[0],old[0]) and torch.equal(w[:,1],old[:,1])
    assert g.check(w)["full_old_score_max_abs_drift"]==0.

def test_full_span_is_no_write_even_when_margin_fails():
    w=torch.tensor([[.1,.2,.3],[.2,.1,.1]],dtype=torch.float32)
    old=w.clone();x=torch.tensor([1.,0.])
    g=OrthogonalTraceProjector(w,torch.eye(2))
    r=local_split_delta(w,x,x@w,0,2,gain=.2,anchor_norms=w.double().norm(dim=0),orthogonal=g)
    assert r["orthogonal_geometry"]["degenerate"] and not r["actual_columns"]
    assert torch.equal(old,w)

def test_direction_cap_preserves_nontrivial_old_scores_and_refuses_drift():
    w=torch.tensor([[1.,.2,.3],[1.,.2,.3],[.1,.3,.2]])
    g=OrthogonalTraceProjector(w,torch.tensor([[1.,1.,0.]]))
    d,receipt=g.project(torch.tensor([2.,-1.,1.]))
    radius=float(w[:,0].double().norm())*1.0001
    r=g.write(w,d,0,2.,radius)
    assert r["norm_limited"] and w[:,0].double().norm()<=radius+1e-6
    assert g.check(w)["full_old_score_max_abs_drift"]<=2e-6
    old=w.clone()
    with pytest.raises(RuntimeError,match="pinned old"):
        g.write(w,torch.tensor([1.,1.,0.],dtype=torch.float64),1,.1,10.)
    assert torch.equal(w,old)
