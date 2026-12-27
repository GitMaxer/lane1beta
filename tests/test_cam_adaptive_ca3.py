import numpy as np
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_adaptive_ca3 import (FEATURES,AdaptiveCA3Rule,trajectory_features,
    fit_read_rule,adaptive_read_trial)
from ziwago.research.cam_retrieval import native_ca3_trajectory
from ziwago.organism.trainer_handoff import data_sha256


def rule(step=1,advantage=.02):
    n=len(FEATURES);return AdaptiveCA3Rule((0.,)*n,(1.,)*n,(0.,)*n,.5,step,advantage)


def test_features_actual_query_separate_and_finite():
    s=np.array([[[1.,0.],[0.,1.]],[[.8,-.4],[-.2,.9]],[[.5,.1],[.5,.6]]])
    x=trajectory_features(s,.5)
    assert x.shape==(2,2,len(FEATURES))
    assert x[0,0,2]==1 and x[1,0,2]==.5 and x[1,0,5]==.5
    assert np.isfinite(x).all()


def test_fallback_tie_and_advantage():
    x=np.zeros((4,2,len(FEATURES)))
    r=rule(2);s,_=r.choose(x);assert list(s)==[2,2]
    w=[0.]*len(FEATURES);w[0]=1.
    r=AdaptiveCA3Rule((0.,)*len(w),(1.,)*len(w),tuple(w),0.,1,.1)
    x[1,0,0]=.5;x[3,1,0]=.05
    assert list(r.choose(x)[0])==[2,1]


def test_train_rule_ridge_finite_and_discriminates():
    x=np.random.default_rng(1).normal(size=(100,len(FEATURES)));y=np.clip(.5+.1*x[:,0],0,1)
    r=fit_read_rule(x,y,ridge=.001,fallback_step=1,advantage=0.)
    assert r.weight[0]>0
    x2=np.stack([np.zeros((1,len(FEATURES))),np.ones((1,len(FEATURES)))])
    assert r.choose(x2)[0][0]==2


def test_native_selected_step_read_not_reconstructed_weights():
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=32,ca3_steps=5),seed=1)
    x=torch.zeros(32);x[:16]=1
    h.ca3_store(x);h.reset_ca3_sequence()
    q=x.clone();q[1]=0
    traj=native_ca3_trajectory(h,q);w=h.w_ca3.clone();rng=h._rng.get_state().clone()
    with adaptive_read_trial(h,rule(1),disposable=True) as r:
        out=h.ca3_retrieve(q)
    assert torch.equal(out,(traj[1]>0).float()) and torch.equal(w,h.w_ca3) and torch.equal(rng,h._rng.get_state())
    assert r[0]['expected_binary_sha256']==data_sha256(out) and h.ca3_metrics()['n_steps']==1
    assert torch.equal(h.ca3_retrieve(q),(traj[-1]>0).float())


@pytest.mark.parametrize('bad',[np.zeros((1,2)),np.array([[0.,1.],[float('nan'),0.]])])
def test_bad_trajectory(bad):
    with pytest.raises(ValueError):trajectory_features(bad,.1)


def test_scope_refuses_missing_disposable_and_nested():
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=32),seed=1)
    with pytest.raises(ValueError):
        with adaptive_read_trial(h,rule()):pass
    with adaptive_read_trial(h,rule(),disposable=True):
        with pytest.raises(ValueError):
            with adaptive_read_trial(h,rule(),disposable=True):pass
