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

def test_bounded_growth_keeps_unsupported_columns_and_certifies_required_cap():
    # Supported original radius .5, unrelated competitor score .75.
    w=torch.tensor([[0.,0.,.75],[0.,0.,.75],[.5,.5,0.]],dtype=torch.float32)
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
    fitted,_,r=convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,radius_cap=2)
    assert r["primal_margin_lower"]==pytest.approx(.25,abs=1e-5)
    assert r["radius_growth_lower_bound_zero"]==pytest.approx(1.5,abs=1e-5)
    assert r["actual_radius_ratio_max"]<=2+1e-6 and r["actual_radius_ratio_min"]>=1-1e-6
    assert torch.equal(fitted[:,2],w[:,2])
    with pytest.raises(ValueError,match="radius cap"):
        convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,radius_cap=2.1)

def test_protected_raw_score_equality_restricts_margin():
    w=torch.tensor([[0.,0.,.75],[0.,0.,.75],[.5,.5,0.]],dtype=torch.float32)
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
    protected=x[:1].clone()
    c,_,r=convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,radius_cap=2,protected_features=protected)
    assert torch.allclose(protected@c,protected@w,atol=2e-6,rtol=0.)
    assert r["primal_margin_lower"]==pytest.approx(-.75,abs=1e-5)
    assert r["dual_margin_upper"]==pytest.approx(-.75,abs=1e-5)
    assert r["protected_raw_score_max_abs_error"]<2e-6

def test_priority_margin_floor_with_identical_conflicting_features():
    # A and B have identical x. Prioritize A by .2; B cannot exceed -.2.
    w=torch.tensor([[0.,0.,0.],[1.,1.,.1],[0.,0.,.1]],dtype=torch.float32)
    x=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    fitted,_,r=convex_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,priority_floor={0:.2})
    assert r["priority_feasible"] and r["priority_min_floor_slack"]>=-2e-6
    assert r["primal_margin_lower"]==pytest.approx(-.2,abs=1e-5)
    assert r["dual_margin_upper"]==pytest.approx(-.2,abs=1e-5)
    assert r["objective_margin_is_B_only"] and torch.equal(fitted[:,2],w[:,2])
