import math
import numpy as np
import pytest
from tools.probes.eos_lens_separability import eos_lens_separability,_lens_support


def run(x=None,w=None,margin=.5,**kwargs):
    if x is None:x=np.array([[0.,1.],[0.,-1.]])
    if w is None:w=np.array([[1.,0.,0.],[0.,-.2,0.]])
    cfg=dict(eos_column=0,labels=['STOP','CONTINUE'],acceptable_content=[[],[1]],
             eventful=[True,True],phase=['stop','onset'],position_ids=['s','c'],family_ids=['a','b'],
             protected=[False,False],anchor_sha256='a'*64,capture_sha256='b'*64,
             protocol_sha256='c'*64,column_norm_cap=1.,update_radius=1.,required_margin=margin,
             independent_labels_declared=True,iterations=128,chunk=1)
    cfg.update(kwargs)
    return eos_lens_separability(x,w,**cfg)


def test_lens_support_strictly_tighter_than_separate_ball_bounds():
    p,upper,q,separate=_lens_support(np.array([0.,1.]),np.array([1.,0.]),1.,1.)
    assert np.linalg.norm(p)<=1. and np.linalg.norm(p-[1.,0.])<=1.
    assert p[1]==pytest.approx(math.sqrt(3)/2)
    assert upper==pytest.approx(math.sqrt(3)/2)
    assert separate==pytest.approx(1.)


def test_stop_bound_and_content_separation():
    r=run(margin=.1)
    assert r['status']=='EOS_ONLY_RELAXED_MARGIN_WITNESS'
    assert r['lens']['candidate_norm']<=1. and r['lens']['candidate_delta_norm']<=1.
    # Requested stop margin .9: lens itself impossible, but separate ball
    # supports at that stop row do not prove impossibility.
    impossible=run(margin=.9, w=np.array([[1.,0.,0.],[0.,-1.,0.]]))
    assert impossible['status']=='EOS_ONLY_LENS_INFEASIBLE_NUMERICALLY'
    assert impossible['lens']['upper']<0
    assert impossible['lens']['separate_ball_upper']>0
    # EOS could satisfy stopping/continue while wrong content still wins.
    bad=run(margin=.05,w=np.array([[1.,0.,0.],[0.,-.1,-.2]]))
    assert bad['status']=='FIXED_CONTENT_MARGIN_BLOCKED'
    assert bad['content_only_blockers']==['c']
    assert not bad['release_permitted']


def test_missing_stop_event_abstains_and_retention_baseline_unknown():
    r=run(margin=.1,eventful=[False,True])
    assert r['observed_stop']==0 and r['observed_onset']==1
    assert r['lens'] is None and r['status']=='INSUFFICIENT_OBSERVED_STOP_OR_CONTINUE'
    r=run(margin=.1,protected=[True,False])
    assert r['status']=='PROTECTED_BASELINE_UNPROVEN'
    assert r['unproven_protected_baselines']==['s']


def test_valid_old_content_margin_is_preserved_in_fixed_geometry():
    r=run(margin=.05,protected=[False,True])
    assert r['rows'][1]['required_margin']==pytest.approx(.2)
    assert r['status']=='INCONCLUSIVE_NUMERICAL_GAP'
    assert not r['live_retention_verified']


def test_unknown_semantics_never_turn_into_stop_or_continue_constraints():
    r=run(margin=.1,labels=['UNKNOWN','CONTINUE'])
    assert r['unknown_positions']==1 and r['observed_stop']==0 and r['lens'] is None


def test_random_2d_lens_support_independently_bruteforce_bound():
    rng=np.random.default_rng(42)
    theta=np.linspace(0,2*np.pi,10001)
    circle=np.stack((np.cos(theta),np.sin(theta)),axis=1)
    for _ in range(40):
        w0=rng.uniform(.1,.99)*circle[rng.integers(len(circle))]
        radius=rng.uniform(.01,1.8);g=rng.normal(size=2)
        point,upper,q,_=_lens_support(g,w0,1.,radius)
        candidates=np.vstack((circle,w0+radius*circle,w0))
        ok=(np.linalg.norm(candidates,axis=1)<=1.+1e-14)&(np.linalg.norm(candidates-w0,axis=1)<=radius+1e-14)
        brute=float(np.max(candidates[ok]@g))
        assert np.linalg.norm(point)<=1. and np.linalg.norm(point-w0)<=radius
        assert upper>=brute-1e-10
        assert float(g@point)>=brute-1e-3
        assert upper==pytest.approx(np.linalg.norm(g-q)+float(q@w0)+radius*np.linalg.norm(q))


def test_borderline_content_margin_is_not_claimed_as_clear_witness():
    r=run(margin=.2)
    assert r['content_margin_uncertain']==['c']
    assert r['status']=='INCONCLUSIVE_NUMERICAL_GAP'


def test_explicit_ambiguity_no_content_legal_label_and_missing_finite_vocabulary_refused():
    with pytest.raises(ValueError):
        run(labels=['UNKNOWN','CONTINUE'],acceptable_content=[[2],[1]])
    with pytest.raises(ValueError):
        run(w=np.array([[1.,0.,0.],[0.,-.2,np.nan]]))
