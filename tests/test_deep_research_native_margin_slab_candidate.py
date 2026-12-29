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
