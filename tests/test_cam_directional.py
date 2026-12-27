"""Frozen-readout Phase VIII contracts (no runtime mutations)."""
import numpy as np
import pytest
from tools.probes.cam_directional import directional_bound,protection_basis,frozen_fit


def test_exact_alias_witness_independent_of_radius():
    W=np.array([[2.,-3.],[.2,.3]],dtype=np.float32)
    x=np.array([1.,0.])
    r=directional_bound(x,x,W,0,1,margin=.05,radius=1e6)
    assert r['exact_collision'] and r['impossible_at_radius']
    assert r['source_norm_bound']==0. and r['required_sum']==.1


def test_actual_nonunit_norms_and_signed_radius_bound():
    W=np.array([[2.,-3.],[0.,0.]])
    r=directional_bound(np.array([1.,0.]),np.array([0.,0.]),W,0,1,margin=.1,radius=.5)
    assert r['source_column_norms']==[2.,3.]
    assert r['source_norm_bound']==5.
    assert r['radius_bound']==pytest.approx(5.+.5*np.sqrt(2))
    assert not r['currently_both_pairwise_met'] and not r['impossible_at_radius']
    reversed_=directional_bound(np.array([0.,0.]),np.array([1.,0.]),W,0,1,margin=.1,radius=.5)
    assert reversed_['impossible_at_radius']


@pytest.mark.parametrize('bad',[float('nan'),-1,0])
def test_bad_margin(bad):
    with pytest.raises(ValueError):directional_bound(np.ones(2),np.zeros(2),np.eye(2),0,1,margin=bad,radius=1.)


def test_basis_exact_rank_and_empty():
    q=protection_basis([[1,0,0],[2,0,0],[0,2,0]],3)
    assert q.shape==(3,2) and np.allclose(q.T@q,np.eye(2))
    assert protection_basis([],3).shape==(3,0)


def test_verified_full_vocabulary_candidate_and_untouched_holdout():
    W=np.array([[0.,0.,0.],[.2,.2,.2]],dtype=np.float32);before=W.copy()
    fit=[('train',np.array([1.,0.]),np.array([-1.,0.]),0,1)]
    hold=[('fresh',np.array([1.,.2]),np.array([-1.,.2]),0,1),('missing',None,None,0,1)]
    result=frozen_fit(W,fit,[[0.,1.]],hold,margin=.05,radius=.5,protect=True)
    assert result['fit_status']=='VERIFIED_LINEAR_FROZEN_CANDIDATE'
    assert result['candidate_train']['both_passed']==1
    assert result['candidate_holdout']['both_passed']==1 and result['candidate_holdout']['pairs_total']==2
    assert result['solver']['proposed_protected_drift']<=1e-5
    assert result['solver']['constraints']==4 and np.array_equal(before,W)
    assert 'candidate' not in result and result['release_permitted'] is False


def test_protected_direction_conflict_requires_witness_not_guess():
    W=np.zeros((2,3),dtype=np.float32)
    p=[('a',np.array([1.,0.]),np.array([-1.,0.]),0,1)]
    r=frozen_fit(W,p,[[1.,0.]],[],radius=2.,protect=True)
    assert r['fit_status']=='NUMERICAL_INFEASIBILITY_WITNESS'
    cert=r['solver']['certificate']
    assert cert['witness']['raw_gap']>cert['numerical_tolerance']
    assert r['candidate_holdout'] is None


def test_incomplete_fit_abstains_and_overlap_rejected():
    W=np.eye(2,dtype=np.float32)
    p=[('a',None,np.ones(2),0,1)]
    assert frozen_fit(W,p,[],[],protect=False)['fit_status']=='ABSTAIN_INCOMPLETE_TRAIN'
    with pytest.raises(ValueError):frozen_fit(W,p,[],p,protect=False)


@pytest.mark.parametrize('bad',[np.array([1+1j,0]),np.array([True,False]),np.array([1e308,0])])
def test_invalid_real_coordinates_rejected(bad):
    with pytest.raises(ValueError):
        directional_bound(bad,np.zeros(2),np.eye(2),0,1,margin=.05,radius=1)
    with pytest.raises(ValueError):
        frozen_fit(np.eye(2),[('a',bad,np.zeros(2),0,1)],[],[])


def test_dense_fit_budget_validated_before_work():
    W=np.eye(2)
    s=np.ones(2);g=-s
    rows=[(str(i),s,g,0,1) for i in range(513)]
    with pytest.raises(ValueError,match='budget'):
        frozen_fit(W,rows,[],[])
    with pytest.raises(ValueError,match='margin'):
        directional_bound(s,g,W,0,1,margin=True,radius=1)
