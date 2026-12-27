"""Simultaneous role constraints; numerical support verified independently."""
import numpy as np
import pytest

from tools.probes.cam_source_sphere_joint import fit_source_spheres, score_roles, protected_basis


def _fit(x,y,w,old=(),**kwargs):
    return fit_source_spheres(np.array(x,dtype=float),np.array(y,dtype=int),np.array(w,dtype=np.float32),
                              (0,1),old,**kwargs)


def test_measured_nonunit_source_spheres_and_full_scan_are_distinct():
    W=np.array([[0.,0.,4.],[2.,.5,0.],[0.,0.,0.]],np.float32)
    before=W.copy();report,candidate=_fit([[1.,0.,0.],[-1.,0.,0.]],[1,-1],W,margin=.2,radius=.5)
    assert report['status']=='VERIFIED_TRAIN_PAIRWISE_SOURCE_SPHERE'
    assert np.array_equal(W,before)
    assert candidate.dtype==W.dtype and np.array_equal(candidate[:,2],W[:,2])
    np.testing.assert_allclose(np.linalg.norm(candidate[:,:2].astype(float),axis=0),[2.,.5],atol=2e-6,rtol=0)
    assert np.linalg.norm(candidate.astype(float)-W.astype(float))<=.5
    assert report['detached_train_full_scan']['paired_margin_pass']==2
    assert report['detached_train_full_scan']['full_registered_margin_pass']<2
    assert not report['release_permitted']


def test_joint_alias_infeasibility_not_individual_fit_failure():
    W=np.eye(2,dtype=np.float32)
    report,candidate=_fit([[1.,0.],[1.,0.]],[1,-1],W,margin=.05,radius=2.)
    assert candidate is None and report['status']=='NUMERICAL_RADIUS_INFEASIBLE_WITNESS'
    v=report['witness'];assert v['radius_infeasible_witness'] and v['lower_shortfall']>.049
    p=np.asarray(v['lambda_values']);assert np.all(p>=0) and abs(p.sum()-1)<1e-12
    signed=np.array([[1.,0.],[-1.,0.]])
    d=p@signed;deficit=.05-signed@(W[:,0]-W[:,1])
    assert np.isclose(v['weighted_deficit'],p@deficit)
    assert np.isclose(v['support_bounds']['frobenius_ball'],2*np.sqrt(2)*np.linalg.norm(d))


def test_source_specific_sphere_stronger_than_large_radius_only():
    W=np.array([[0.,0.],[.1,.1]],np.float32)
    report,candidate=_fit([[1.,0.],[-1.,0.]],[1,-1],W,margin=.3,radius=2.)
    w=report['witness']
    assert candidate is None and w['selected_support']=='source_sphere_protected'
    assert w['lower_shortfall']>.099 and w['support_bounds']['frobenius_ball']>2.


def test_protected_rounded_candidate_and_bound():
    W=np.array([[0.,0.],[2.,.5],[1.,.25]],np.float32)
    old=[[0.,0.,1.]]
    out,candidate=_fit([[1.,0.,0.],[-1.,0.,0.]],[1,-1],W,old,margin=.2,radius=.5)
    assert out['status']=='VERIFIED_TRAIN_PAIRWISE_SOURCE_SPHERE'
    q=protected_basis(old,3)
    assert np.linalg.norm(q.T@(candidate.astype(float)-W.astype(float)))<=1e-5
    out,candidate=_fit([[1.,0.,0.],[-1.,0.,0.]],[1,-1],W,[[1.,0.,0.]],margin=.1,radius=2.)
    assert candidate is None and out['witness']['radius_infeasible_witness']


def test_known_feasible_random_corrections_never_false_certified():
    rng=np.random.default_rng(42)
    for _ in range(10):
        W=rng.normal(size=(5,2)).astype(np.float32)
        # Exact source fixed-protection component retained; rotate actual free
        # component of each column independently and retain its measured norm.
        candidate=W.astype(float).copy()
        t=.4;rotation=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        candidate[:2]=rotation@candidate[:2]
        candidate=candidate.astype(np.float32)
        v=candidate[:,0].astype(float)-candidate[:,1].astype(float)
        x=rng.normal(size=(6,5));x[:3]+=3*v;x[3:]-=3*v
        y=np.where(np.arange(6)<3,1,-1)
        margin=min(.2,float((y*(x@v)).min())*.5)
        if margin<=0:continue
        r=float(np.linalg.norm(candidate.astype(float)-W.astype(float)))+1e-4
        report,_=_fit(x,y,W,[[0.,0.,0.,0.,1.]],margin=margin,radius=r)
        assert not report['witness']['radius_infeasible_witness']


@pytest.mark.parametrize('bad',[dict(radius=True),dict(radius=-1),dict(margin=0),dict(drift=.1),dict(sweeps=0)])
def test_bad_bounded_arguments(bad):
    with pytest.raises(ValueError):_fit([[1.,0.],[-1.,0.]],[1,-1],np.eye(2),**bad)


def test_zero_source_column_abstains_and_heldout_separate_scan():
    report,candidate=_fit([[1.,0.],[-1.,0.]],[1,-1],[[1.,0.],[0.,0.]])
    assert candidate is None and report['status']=='ABSTAIN_ZERO_SOURCE_COLUMN'
    w=np.eye(2,dtype=np.float32)
    assert score_roles(np.array([[1.,0.]]),np.array([1]),w,(0,1),.05)['paired_margin_pass']==1
