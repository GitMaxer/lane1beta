"""Numerical active sets, dual support, bounded slack and matched null."""
import math
import pytest
import torch

from ziwago.research.cam_pair_joint import minnorm_two,solve_joint,support_witness,joint_request
from ziwago.research.cam_axis_credit import AxisCreditPolicy,bounded_delta

def d(v):return torch.tensor(v,dtype=torch.float64)


def test_two_active_minimum_orthogonal():
    A=torch.eye(2,dtype=torch.float64);b=d([1.,2.])
    z,r=solve_joint(A,b,3.)
    assert torch.allclose(z,b) and r['status']=='full_feasible'
    assert r['kkt']['active_rows']==[0,1] and r['kkt']['multipliers']==[1.,2.]
    assert r['solution_norm']==pytest.approx(math.sqrt(5))
    assert r['slack_upper_bound']==0


def test_single_active_and_collinear_redundant():
    z,r=minnorm_two(d([[1.,0.],[1.,1.]]),d([1.,.5]))
    assert torch.equal(z,d([1.,0.])) and r['active_rows']==[0]
    z,r=minnorm_two(d([[1.,0.],[1.,0.]]),d([1.,2.]))
    assert torch.equal(z,d([2.,0.])) and r['active_rows']==[1]


def test_opposite_rows_conflict_certified_not_fake_solution():
    A=d([[1.,0.],[-1.,0.]]);b=d([1.,1.])
    assert minnorm_two(A,b) is None
    z,r=solve_joint(A,b,10.)
    assert r['status']=='radius_infeasible_witness'
    assert r['slack_upper_bound']==pytest.approx(1.,abs=1e-8)
    assert 1.-r['witness']['numerical_guard']-1e-12<=r['slack_lower_bound']<=1.
    assert float(z.norm())<1e-8
    lam=d(r['witness']['lambda_values'])
    assert float(lam@b)-10*float((A.T@lam).norm())>0.99999


def test_radius_limited_minimax_slack_has_dual_gap():
    A=torch.eye(2,dtype=torch.float64);b=d([1.,1.])
    z,r=solve_joint(A,b,1.)
    assert float(z.norm())<=1.
    assert r['status']=='radius_infeasible_witness'
    assert r['slack_upper_bound']==pytest.approx(1-2**-.5,abs=1e-7)
    assert r['slack_gap']<1e-7
    assert torch.allclose(z,d([2**-.5,2**-.5]),atol=1e-7,rtol=0)


def test_zero_radius_or_already_satisfied():
    A=torch.eye(2,dtype=torch.float64)
    z,r=solve_joint(A,d([.2,-.1]),0.)
    assert torch.equal(z,torch.zeros(2,dtype=torch.float64)) and r['slack_upper_bound']==pytest.approx(.2)
    assert r['witness']['radius_infeasible_witness']
    z,r=solve_joint(A,d([-.1,-.2]),0.)
    assert r['status']=='full_feasible' and r['solution_norm']==0.


def test_joint_null_same_norm_and_no_predicted_margin_change():
    Q=d([[1.],[0.],[0.],[0.]])
    read=d([1.,1.,0.,1.]);partner=d([2.,0.,1.,1.]);w=d([.0,-.8,.8,0.])
    a,r,A=joint_request(read,partner,w,Q,sign=1,radius=.5,margin=.05)
    b,t,B=joint_request(read,partner,w,Q,sign=1,radius=.5,margin=.05,rotated=True)
    assert torch.equal(A,B)
    assert float(a.norm())==pytest.approx(float(b.norm()),abs=1e-12)
    assert float((Q.T@a).norm())<1e-9 and float((Q.T@b).norm())<1e-9
    assert float((A@(2*b)).norm())<1e-8
    assert r['slack_upper_bound']<max(r['requested_deficits'])
    assert t['matched_null_available']


def test_protected_zero_row_support_and_combined_cap():
    Q=d([[1.],[0.],[0.]])
    read=d([1.,0.,0.]);partner=d([0.,1.,0.]);w=d([-1.,1.,0.])
    half,r,A=joint_request(read,partner,w,Q,sign=1,radius=.5,margin=.05)
    assert r['witness']['radius_infeasible_witness'] and r['slack_lower_bound']>1.
    W=torch.zeros((3,2),dtype=torch.float32);aux=torch.stack((half,-half),dim=1)
    out,receipt=bounded_delta(W,W.clone(),read,d([.5,-.5]),.1,Q,aux,AxisCreditPolicy('joint',radius=.025))
    assert receipt['step_cap_met'] and receipt['protected_drift_met'] and receipt['wave_radius_met']
    assert float(out.double().norm())<=.025


def test_support_certificate_valid_for_random_ball_samples():
    g=torch.Generator().manual_seed(7);A=torch.randn((2,6),generator=g,dtype=torch.float64);b=d([2.,1.]);R=.3
    r=support_witness(A,b,R);l=d(r['lambda_values'])
    assert float(l.sum())==pytest.approx(1.) and float(l.min())>=0
    assert r['weighted_deficit']==pytest.approx(float(l@b))
    assert r['support_upper_bound']==pytest.approx(R*float((A.T@l).norm()))
    for v in torch.randn((20,6),generator=g,dtype=torch.float64):
        v=v/v.norm()*R;assert float((b-A@v).max())+1e-9>=r['slack_lower_bound']


def test_near_singular_not_unbounded_infeasibility_claim():
    A=d([[1.,0.],[-1.,1e-12]]);b=d([1.,1.])
    z,r=solve_joint(A,b,1.)
    assert r['witness']['radius_infeasible_witness']
    assert r['unbounded_full_min_norm'] is None
    assert r['slack_lower_bound']>.99


def test_policy_bounds():
    with pytest.raises(ValueError):AxisCreditPolicy('joint',joint_strength=2)
    with pytest.raises(ValueError):AxisCreditPolicy('joint_rotated',joint_margin=-1)


def test_receipt_gram_rechecks_kkt_and_support_without_raw_feature_vectors():
    A=d([[1.,2.,0.],[-1.,0.,1.]]);b=d([1.2,.9]);z,r=solve_joint(A,b,.3)
    G=d(r['projected_gram']);l=d(r['kkt']['multipliers']);v=d(r['witness']['lambda_values'])
    assert torch.allclose(A@z,G@l,atol=1e-9,rtol=0)
    assert r['solution_norm']**2==pytest.approx(float(l@G@l),abs=1e-9)
    assert r['witness']['support_upper_bound']==pytest.approx(.3*math.sqrt(max(0.,float(v@G@v))),abs=1e-9)
    assert r['witness']['weighted_deficit']==pytest.approx(float(v@b))
    assert r['slack_lower_bound']<=r['slack_upper_bound']+1e-9


def test_full_native_step_audit_optimistic_support_from_gram():
    from tools.probes.cam_joint_fullstep_audit import fullstep_witness
    r=fullstep_witness(dict(native_requested_norm=.1,joint=dict(projected_gram=[[1.,0.],[0.,1.]],actual_pre_margins=[-1.,-1.])))
    assert r['full_native_step_infeasible'] and r['slack_lower_bound']>.9
    assert r['optimistic_full_step_radius']==pytest.approx(math.sqrt(2)*.1)
    assert r['weighted_deficit']-r['support_upper_bound']>=r['slack_lower_bound']
    q=fullstep_witness(dict(native_requested_norm=10.,joint=dict(projected_gram=[[1.,0.],[0.,1.]],actual_pre_margins=[1.,1.])))
    assert not q['full_native_step_infeasible'] and q['slack_lower_bound']==0.
