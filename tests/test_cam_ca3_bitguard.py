"""Actual native CA3 trajectory bitguard, exact fallback and no stacked rule."""
import base64
import numpy as np
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_bitguard import (BitGuardRule,FEATURES,flip_features,bitguard_trial,fit_flip_rule)
from tools.probes.cam_native_ca3_frontier import _ca3_receipt


def owner():
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=64,ca3_steps=6),seed=7)
    gen=torch.Generator().manual_seed(7)
    for _ in range(8):
        t=torch.zeros(64);t[torch.randperm(64,generator=gen)[:32]]=1.
        h.ca3_store(t);h.reset_ca3_sequence()
    h._ach=1.;h.adenosine=0.;h.tick_n=0
    return h


def rule(intercept=.75):
    return BitGuardRule((0.,)*len(FEATURES),(1.,)*len(FEATURES),(0.,)*len(FEATURES),intercept,.5)


def test_native_guard_captures_actual_trajectory_and_releases_scope():
    h=owner();q=torch.arange(64).remainder(2).float()
    receipt=_ca3_receipt(h);ordinary=h.ca3_retrieve(q)
    with bitguard_trial(h,rule(),disposable=True) as rows:
        result=h.ca3_retrieve(q)
        with pytest.raises(ValueError):
            with bitguard_trial(h,rule(),disposable=True):pass
    r=rows[0];states=np.frombuffer(base64.b64decode(r["trajectory_fp32_base64"]),dtype="<f4").reshape(r["trajectory_shape"])
    assert torch.equal(ordinary,torch.from_numpy((states[-1]>0).astype(np.float32)))
    mask,candidates,_,_=rule().choose(states,.125)
    assert np.array_equal(mask,candidates)
    assert torch.equal(result,torch.from_numpy(((q.numpy()>0)^mask[0]).astype(np.float32)))
    assert not r["extra_trajectory_computation"] and r["target_blind"]
    assert _ca3_receipt(h)==receipt and torch.equal(h.ca3_retrieve(q),ordinary)
    assert "cam_bitguard_selected_bits" not in h.ca3_metrics()


def test_guard_raw_fallback_and_unsupported_native_cue():
    h=owner();q=torch.arange(64).remainder(2).float()
    ordinary=h.ca3_retrieve(q*.75)
    with bitguard_trial(h,rule(0.),disposable=True) as rows:
        assert torch.equal(h.ca3_retrieve(q),q)
        assert torch.equal(h.ca3_retrieve(q*.75),ordinary)
    assert rows[0]["selected_bits"]==[] and rows[1]["source"]=="native_unmodified"


def test_feature_training_validations():
    states=np.array([[0.,1.],[.3,-.4]],dtype=np.float32)
    feature,candidate=flip_features(states,.125)
    assert feature.shape==(1,2,len(FEATURES)) and candidate.tolist()==[[True,True]]
    with pytest.raises(ValueError):flip_features(states*.75,.125)
    with pytest.raises(ValueError):fit_flip_rule(feature.reshape(2,-1),[0,2],ridge=.1)
    fitted=fit_flip_rule(feature.reshape(2,-1),[0,1],ridge=.1,width=2)
    assert fitted.choose(states,.125)[0].shape==(1,2)
