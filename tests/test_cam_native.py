"""Tiny real Flat CAM bridge; no private data, native assimilation or G3 claim."""
import copy
from types import SimpleNamespace

import pytest
import torch

from test_trace_first_trainer import tiny
from ziwago.research.cam_policy import (CAMPolicy, _evaluation_trial, current_cue_policy,
                                         current_ca3_steps, mix_native_cues)
from ziwago.research.cam_native import run_native_cam_comparison
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.evaluation.native_generation_probe import GenerationCase


def test_scope_and_controls_no_target_or_training():
    owner=object();core=SimpleNamespace(_evaluation_depth=0,life=SimpleNamespace(hippo=SimpleNamespace(episodic=owner)))
    other=SimpleNamespace(_evaluation_depth=1)
    policy=CAMPolicy(group_episodic_tdr=True,ca3_read_iteration=2)
    assert current_ca3_steps(owner,5)==5
    assert current_cue_policy(core,cortical_learning=False,include_auxiliary_heads=False) is None
    with _evaluation_trial(core,policy) as receipt:
        with pytest.raises(RuntimeError,match='read-only'):current_ca3_steps(owner,5)
        with pytest.raises(RuntimeError,match='read-only'):current_cue_policy(core,cortical_learning=False,include_auxiliary_heads=False)
        core._evaluation_depth=1
        assert current_cue_policy(other,cortical_learning=False,include_auxiliary_heads=False) is None
        with pytest.raises(RuntimeError,match='teaching'):current_cue_policy(core,cortical_learning=True,include_auxiliary_heads=False)
        assert current_ca3_steps(owner,5)==2
        assert current_cue_policy(core,cortical_learning=False,include_auxiliary_heads=False)==policy
        assert receipt=={'cue_interventions':1,'ca3_calls':1,'ca3_shortened_calls':1}
        with pytest.raises(ValueError):
            with _evaluation_trial(core,policy):pass
    assert current_ca3_steps(owner,5)==5
    for kw in ({'readout_gain':-.1},{'tdr_gain':float('nan')},{'ca3_read_iteration':True},{'group_episodic_tdr':1}):
        with pytest.raises(ValueError):CAMPolicy(**kw)


def test_cam_mixture_keeps_query_and_ca3_amplitude_and_group_mass():
    q=torch.tensor([1.,0.]);v=torch.tensor([0.,1.]);a=.1*v;z=torch.zeros(2)
    result,m=mix_native_cues(CAMPolicy(group_episodic_tdr=True),q,None,z,v,v,a)
    expected=torch.tensor([1.,1.1]);expected/=expected.norm()
    assert torch.allclose(result,expected) and m['gains']['episodic']==.5
    assert not m['decoder_logit_path'] and not m['release_permitted']
    result,m=mix_native_cues(CAMPolicy(episodic_gain=0,tdr_gain=0),q,None,z,v,v,a)
    expect=torch.tensor([1.,.1]);expect/=expect.norm()
    assert torch.allclose(result,expect)
    with pytest.raises(ValueError):mix_native_cues(CAMPolicy(tdr_gain=0),q,None,z,v,torch.tensor([float('inf'),0.]),a)


def test_actual_native_ca3_control_and_exact_rollback(tiny):
    hippo=tiny.life.hippo.episodic
    cue=torch.ones(hippo.cfg.n_ca3);cue[::2]=-1
    baseline=data_sha256(tiny.export_runtime_state())
    with tiny.evaluation_context(strict_content=True):
        expected=hippo.ca3_retrieve(cue);nominal=hippo.ca3_metrics()['n_steps']
    assert data_sha256(tiny.export_runtime_state())==baseline
    with _evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1)) as receipt:
        with tiny.evaluation_context(strict_content=True):
            selected=hippo.ca3_retrieve(cue);metrics=hippo.ca3_metrics().copy()
            assert metrics['n_steps']==1 and metrics['cam_nominal_steps']==nominal
        assert receipt['ca3_shortened_calls']==1
    assert selected.shape==expected.shape and data_sha256(tiny.export_runtime_state())==baseline


def test_actual_native_cam_comparison(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    forced=[NativeReplayCase('a','family-a','Which neuron','neurons',('neurons',))]
    free=[GenerationCase('b','family-b','Where brain',('brain',))]
    before=data_sha256(tiny.export_runtime_state())
    kwargs=dict(anchor_path=path,anchor_receipt=anchor,policies={'half':CAMPolicy(readout_gain=.5,ca3_read_iteration=1)},disposable=True,max_positions=3,max_tokens=1,max_physical_ticks=256,max_seconds=60.)
    result=run_native_cam_comparison(tiny,forced,free,**kwargs)
    assert result['status']=='DIAGNOSTIC_NOT_ACCEPTED' and result['same_initial_anchor']
    assert not result['same_target_state_before_scoring'] and not result['release_permitted']
    assert not result['retention_verified'] and data_sha256(tiny.export_runtime_state())==before
    assert set(result['arms'])=={'baseline','half'}
    assert result['arms']['half']['interventions']['cue_interventions']>0
    assert result['arms']['baseline']['interventions']['cue_interventions']==0
    for arm in result['arms'].values():
        assert arm['capture_metrics']['positions']==2 and arm['free_generation']['case_count']==1
        assert arm['runtime_state_restored']
    with pytest.raises(ValueError,match='leakage'):
        run_native_cam_comparison(tiny,forced,[GenerationCase('b','family-a','Where brain',('brain',))],**kwargs)
    assert data_sha256(tiny.export_runtime_state())==before


def test_native_overlap_policy_requires_observed_pool_c_receipt():
    from ziwago.research.cam_policy import observed_episodic_tdr_overlap
    e={"mesh_source_episode_ids":[3,7]};t={"forced_target":0,"pool_c_selected":1,"decoder_whitelist":False}
    assert observed_episodic_tdr_overlap(e,t) is True
    assert observed_episodic_tdr_overlap(e,{**t,'pool_c_selected':0}) is False
    assert observed_episodic_tdr_overlap(e,{**t,'forced_target':1}) is None
    assert observed_episodic_tdr_overlap(e,None) is None
    q=torch.tensor([1.,0.]);v=torch.tensor([0.,1.]);z=torch.zeros(2)
    p=CAMPolicy(group_by_observed_overlap=True)
    a,report=mix_native_cues(p,q,None,z,v,v,z,observed_overlap=True)
    b,unknown=mix_native_cues(p,q,None,z,v,v,z,observed_overlap=None)
    assert a[1]<b[1] and report['grouping']=='observed_pool_c_upper_bound'
    assert unknown['observed_overlap'] is None
