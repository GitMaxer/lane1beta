"""Numerical support bounds and actual native same-prefix witness."""
import math

import numpy as np
import pytest
import torch

from tools.probes.nightlab_round15_physical_margin import (
    CAP,PAIR,H,ZERO,best_upper,support_upper,robust_lower,materialize,native_trial)
from tools.probes.nightlab_round05_native_response import fixture
from tools.probes.nightlab_round07_prefix_response import _capture_free
from tools.probes.nightlab_round13_native_strata import prefix_anchor,state_hash
from ziwago.organism.trainer_handoff import data_sha256


def test_random_materialized_column_pairs_do_not_exceed_necessary_bound():
    g=np.random.default_rng(42)
    for _ in range(80):
        w=g.normal(size=(6,2));w/=np.linalg.norm(w,axis=0)
        new=w+g.normal(scale=.04,size=w.shape);new/=np.linalg.norm(new,axis=0)
        radius=np.linalg.norm(new-w)+1e-12
        v=new[:,0]-new[:,1];v0=w[:,0]-w[:,1]
        u=g.normal(size=(5,6));e=g.uniform(0.,.1,size=5)
        lam=g.uniform(size=5);lam/=lam.sum()
        upper=support_upper(u,e,v0,radius,1.,lam)
        actual=robust_lower(u,e,v)
        assert actual<=upper['upper_bound']+1e-10
        assert actual<=best_upper(u,e,v0,radius,1.)['upper_bound']+1e-10


def test_robust_ball_and_finite_observed_exclusions_differ():
    u=np.array([[1.,0.]])
    v=np.array([.5,0.])
    finite=best_upper(u,[0.],v,0.,1.)
    ball=best_upper(u,[2.],v,0.,1.)
    assert finite['raw_upper_bound']==pytest.approx(.5)
    assert ball['raw_upper_bound']==pytest.approx(-.5)
    # A hypothetical adversarial point inside a declared large ball is
    # not a measured physical response; exclusion does not refute finite set.
    assert robust_lower(u,[2.],v)==pytest.approx(-.5)
    assert robust_lower(u,[0.],v)==pytest.approx(.5)


def test_opposite_label_common_margin_has_zero_necessary_ceiling():
    u=np.array([[1.,2.],[-1.,-2.]])
    r=best_upper(u,[0.,0.],np.array([0.,0.]),.25,1.)
    assert r['upper_bound']<1e-8
    assert len(r['support'])==2


def test_ball_lower_matches_explicit_worst_signed_displacement():
    u=np.array([[.4,-.8],[.8,.5]])
    e=np.array([.1,.2]);v=np.array([.7,.3])
    actual=np.min((u-e[:,None]*v[None,:]/np.linalg.norm(v))@v)
    assert robust_lower(u,e,v)==pytest.approx(actual,rel=1e-15,abs=1e-15)


def test_original_dtype_materialization_checks_final_not_pre_normalization_radius():
    torch.manual_seed(19)
    w=torch.nn.functional.normalize(torch.randn(16,6),dim=0)
    x=torch.randn(2,16,dtype=torch.float64).numpy()
    proposal,r=materialize(w,0,1,x,[.01,.02],[1,1],.05,CAP)
    assert proposal.dtype==w.dtype and r['final_radius']<=.05 and max(r['final_norms'])<=CAP
    assert torch.equal(proposal[:,2:],w[:,2:])
    v=(proposal[:,0].double()-proposal[:,1].double()).numpy()
    assert r['calibration_ball_lower']==pytest.approx(robust_lower(x,[.01,.02],v))


def test_actual_native_pair_read_and_logits_match_materialized_candidate_and_restore():
    c=fixture(19,capacitance=2.,ff_strength=.05,dwell=6)
    before=state_hash(c);prepared,free,_=_capture_free(c)
    prefix=[free[0]['raw_metrics']['raw_argmax']]
    anchor=prefix_anchor(c,prepared,prefix)
    base=native_trial(c,prepared,anchor,prefix,ZERO)
    pert=native_trial(c,prepared,anchor,prefix,(H/4,H/4,0.,0.))
    assert base['eventful'] and pert['eventful']
    drift=float((pert['read'].double()-base['read'].double()).norm())
    w=c.spiking_language_loop.w_projector.detach().clone()
    ids=list(c.spiking_language_loop.token_ids);y,z=map(ids.index,PAIR)
    proposal,r=materialize(w,y,z,base['read'].double().numpy()[None,:],[drift],[1],.05,CAP)
    actual=native_trial(c,prepared,anchor,prefix,(H/4,H/4,0.,0.),proposal)
    assert actual['physical_sha']==pert['physical_sha']
    assert data_sha256(actual['read'])==data_sha256(pert['read'])
    v=(proposal[:,y].double()-proposal[:,z].double()).numpy()
    expected=float(actual['read'].double().numpy()@v)
    got=float(actual['score'][y]-actual['score'][z])
    assert abs(got-expected)<1e-6
    assert state_hash(c)==before and actual['restored_sha']==before
