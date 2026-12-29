import torch
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_margin_slab_candidate import select_slab_candidate,preview_joint

def test_binding_source_slab_improves_feasible_current_training_margin_without_mutation():
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.],[0.,0.,0.,0.]],dtype=torch.float64)
    old=w.clone()
    X=torch.tensor([[1.,0.,0.],[0.,1.,0.]],dtype=w.dtype)
    y=torch.tensor([0,0]);g=CoupledMarginGuard(w,X,y,3)
    read=torch.tensor([1.,2.,1.],dtype=w.dtype);ref=torch.tensor([0.,0.,1.],dtype=w.dtype)
    raw=read/read.norm();scores=read@w
    coef={1:.2};radii={1:2.}
    d,r=select_slab_candidate(g,w,read,scores,1,3,coef,raw,ref,radii)
    assert torch.equal(w,old)
    assert r["preview"][r["chosen"]]["objective"]>=r["preview"]["raw"]["objective"]
    assert d.norm()<=ref.norm()+1e-9
    # Only actual guard, not preview, is allowed to write.
    g.apply(w,{1:coef[1]*d},radii)
    assert g.check(w)["role_shortfall"]<=2e-6

def test_preview_exactly_matches_actual_rounded_column_write():
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.]],dtype=torch.float32)
    X=torch.tensor([[1.,0.]],dtype=w.dtype)
    g=CoupledMarginGuard(w,X,torch.tensor([0]),3)
    read=torch.tensor([0.,1.],dtype=w.dtype)
    scores=read@w;d=read.double();coefs={2:.2,3:-.1};radii={2:2.,3:2.}
    p=preview_joint(g,w,read,scores,2,3,coefs,d,radii)
    actual=g.apply(w,{c:v*d for c,v in coefs.items()},radii)
    assert abs(p["scale"]-actual["scale"])<1e-12
    assert abs(p["rounded_delta_norm"]-actual["actual_delta_norm"])<1e-7
    after=read@w
    assert abs(p["role"]-float(after[2]-after[3]))<1e-7

def test_zero_reference_still_permits_bounded_feasible_direction():
    w=torch.zeros(3,4,dtype=torch.float64)
    X=torch.tensor([[1.,0.,0.]],dtype=w.dtype)
    g=CoupledMarginGuard(w,X,torch.tensor([0]),3)
    read=torch.tensor([0.,1.,0.],dtype=w.dtype)
    d,receipt=select_slab_candidate(g,w,read,read@w,2,3,{2:.2},read,torch.zeros_like(read),{2:1.},budget_sq=1.)
    assert d.norm()<=1.+1e-9
    assert receipt["preview"][receipt["chosen"]]["valid"]
    assert receipt["preview"][receipt["chosen"]]["content"]>0

def test_local_slab_respects_dynamic_full_inventory_and_raw_budget():
    from tools.probes.deep_research.native_coupled_margin_projector import coupled_local_delta,reference_basis
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.],[0.,0.,0.,0.]],dtype=torch.float64)
    wide=torch.tensor([[1.,0.,0.]],dtype=w.dtype)
    X=torch.cat([wide,torch.tensor([[0.,1.,0.]],dtype=w.dtype)])
    g=CoupledMarginGuard(w,X,torch.tensor([0,0]),3)
    read=torch.tensor([1.,2.,1.],dtype=w.dtype)
    q=reference_basis(wide)
    r=coupled_local_delta(w,read,read@w,2,3,gain=.2,anchor_norms=w.norm(dim=0).clamp_min(.1),
                          guard=g,q=q,direction_policy="slab")
    assert r["direction_selection"] is not None
    assert r["orthogonal_geometry"]["residual_norm_sq"]<=r["orthogonal_geometry"]["reference_residual_norm_sq"]+1e-8
    assert max(g.check(w)["content_shortfall"],g.check(w)["role_shortfall"])<=2e-6
