import torch
import pytest
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard

def fixture():
    # A content target 0, near rival 1, distant rival 2, EOS 3. Old margin .1.
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.]],dtype=torch.float64)
    x=torch.tensor([[1.,0.]],dtype=torch.float64)
    return w,x,torch.tensor([0],dtype=torch.long)

def test_joint_target_rival_cancellation_admits_what_single_write_cannot():
    w,x,y=fixture()
    d=torch.tensor([-.15,.0],dtype=w.dtype)
    g=CoupledMarginGuard(w,x,y,3)
    one=g.apply(w,{0:d},{0:2.})
    assert one["scale"]<1e-12
    joint=g.apply(w,{0:d,1:d,3:d},{0:2.,1:2.,3:2.})
    assert joint["scale"]==1. and joint["columns"]==[0,1,3]
    assert g.check(w)["role_shortfall"]<=2e-6

def test_full_vocab_unchanged_rival_limits_when_selected_rival_is_depressed():
    w,x,y=fixture();w[0,2]=.19
    g=CoupledMarginGuard(w,x,y,3)
    d=torch.tensor([-.2,.0],dtype=w.dtype)
    r=g.apply(w,{0:d,1:d},{0:2.,1:2.})
    assert r["scale"]==pytest.approx(.05)
    assert w[0,0]-w[0,2]==pytest.approx(.1)

def test_stop_floor_protected_from_every_content_column():
    w,x,_=fixture();w[0,3]=.4
    g=CoupledMarginGuard(w,x,torch.tensor([3]),3)
    delta=torch.tensor([.4,0.],dtype=w.dtype)
    r=g.apply(w,{2:delta},{2:2.})
    assert r["scale"]==1.
    r=g.apply(w,{1:delta},{1:2.})
    assert r["scale"]==pytest.approx(.25)
    assert g.check(w)["role_shortfall"]<=2e-6

def test_norm_cap_directional_no_radial_rescaling():
    w,x,y=fixture();g=CoupledMarginGuard(w,x,y,3)
    d=torch.tensor([0.,1.],dtype=w.dtype)
    r=g.apply(w,{0:d},{0:.5})
    assert r["scale"]==pytest.approx(.4)
    assert float(w[:,0].norm())==pytest.approx(.5)
    assert w[0,0]==pytest.approx(.3)

def test_initial_wrong_margin_is_not_claimed_or_degraded():
    w,x,y=fixture();w[0,2]=.5
    g=CoupledMarginGuard(w,x,y,3)
    r=g.apply(w,{2:torch.tensor([.1,0.],dtype=w.dtype)},{2:2.})
    assert r["scale"]==0 and not r["columns"]
    assert g.content_floor.item()==pytest.approx(-.2)

def test_foreign_write_and_bad_proposal_fail_closed():
    w,x,y=fixture();g=CoupledMarginGuard(w,x,y,3)
    old=w.clone()
    with pytest.raises(ValueError):
        g.apply(w,{0:torch.tensor([float("nan"),0.])},{0:2.})
    assert torch.equal(w,old)
    w[0,0]+=.01
    with pytest.raises(RuntimeError,match="foreign"):
        g.apply(w,{0:torch.zeros(2)},{0:2.})
    with pytest.raises(RuntimeError,match="foreign"):
        g.check(w)

def test_rounded_float32_multirow_matches_brute_force_and_rolls_back():
    torch.manual_seed(630)
    w=torch.randn(8,19,dtype=torch.float32)*.05
    x=torch.randn(7,8)
    y=torch.tensor([0,2,18,3,18,7,5])
    g=CoupledMarginGuard(w,x,y,18)
    for step in range(8):
        cols=torch.randperm(19)[:4].tolist()
        proposal={c:torch.randn(8)*.03 for c in cols}
        old=w.clone()
        try:
            out=g.apply(w,proposal,{c:2. for c in cols})
        except RuntimeError as err:
            assert "rounded" in str(err)
            assert torch.equal(w,old)
        else:
            assert all(torch.equal(w[:,c],old[:,c]) for c in range(19) if c not in out["columns"])
        assert g.check(w)["content_shortfall"]<=2e-6
        assert g.check(w)["role_shortfall"]<=2e-6

def test_noncompeting_near_margin_float32_brute_force_scale():
    torch.manual_seed(6303)
    w=torch.randn(6,23,dtype=torch.float64)/4
    x=torch.randn(9,6,dtype=torch.float64)
    y=torch.tensor([0,1,22,18,22,9,10,3,4])
    g=CoupledMarginGuard(w,x,y,22)
    cols=[2,3,7,22]
    ds=torch.randn(9,4,dtype=torch.float64)*.1
    scalar=g._margin_scale(cols,ds)
    full=torch.zeros_like(g.scores)
    full[:,cols]=ds
    brute=1.
    for i,t in enumerate(y.tolist()):
        for c in range(w.shape[1]):
            if c==t:continue
            floor=g.role_floor[i] if t==22 or c==22 else g.content_floor[i]
            slack=g.scores[i,t]-g.scores[i,c]-floor
            slope=full[i,t]-full[i,c]
            if slope<0:brute=min(brute,float(slack.clamp_min(0)/(-slope)))
    assert scalar==pytest.approx(brute,abs=1e-12)

def test_preregistered_direction_blends_preserve_nullspace_displacement_budget():
    from tools.probes.deep_research.native_coupled_margin_projector import reference_basis,matched_direction
    q=reference_basis(torch.tensor([[1.,0.,0.]],dtype=torch.float64))
    x=torch.tensor([2.,1.,0.],dtype=torch.float64)
    old,og=matched_direction(x,q,0.)
    assert torch.allclose(old,torch.tensor([0.,1.,0.],dtype=x.dtype))
    for scale in (.25,.5,1.):
        d,g=matched_direction(x,q,scale)
        assert d.norm().item()==pytest.approx(old.norm().item())
        assert g["score_slope"]>=og["score_slope"]
        assert g["reference_residual_norm_sq"]==pytest.approx(1.)

def test_coupled_native_local_plan_preserves_old_full_margins_and_budget():
    from tools.probes.deep_research.native_coupled_margin_projector import reference_basis,coupled_local_delta
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.]],dtype=torch.float64)
    x=torch.tensor([[1.,0.]],dtype=torch.float64)
    y=torch.tensor([0]);g=CoupledMarginGuard(w,x,y,3)
    q=reference_basis(x);read=torch.tensor([.1,1.],dtype=w.dtype)
    old=w.clone()
    r=coupled_local_delta(w,read,read@w,2,3,gain=.1,anchor_norms=torch.ones(4),
                            guard=g,q=q,blend=1.)
    assert r["actual_delta_norm"]<=r["requested_delta_norm"]+1e-9
    assert all(torch.equal(old[:,j],w[:,j]) for j in range(4) if j not in r["actual_columns"])
    assert g.check(w)["role_shortfall"]<=2e-6
