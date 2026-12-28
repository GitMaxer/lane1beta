import torch
import pytest
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

def test_exact_conflict_dual_bound_and_spheres():
    w=torch.tensor([[0.,0.,0.],[1.,1.,.1],[0.,0.,.1]],dtype=torch.float32)
    x=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    fitted,active,r=convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1)
    assert r["dual_margin_upper"]<1e-5 and r["primal_margin_lower"]>=-1e-5
    assert r["duality_gap"]<1e-5
    assert torch.equal(fitted[:,2],w[:,2]) and torch.allclose(fitted.norm(dim=0),w.norm(dim=0))
    assert active==(0,1) and not r["release_permitted"]

def test_separated_rows_positive_certified_margin():
    w=torch.tensor([[0.,0.,0.],[0.,0.,.1],[1.,1.,.1]],dtype=torch.float32)
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
    _,_,r=convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1)
    assert r["primal_margin_lower"]==pytest.approx(.9,abs=1e-6)
    assert r["duality_gap"]<1e-5

def test_no_null_space_refused():
    with pytest.raises(ValueError,match="nonempty complement"):
        convex_margin_sphere_fit(torch.eye(2),torch.eye(2),(0,1),(0,1),eos=1)
