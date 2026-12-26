"""CPU reproductions of memory admission, replay, and CA3 trace integrity."""
from types import SimpleNamespace

import pytest
import torch

from test_v19_apical_feedback import readout_with_episode
from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.memory.hippocampus import Hippocampus, valid_language_replay_payload
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.sleep import retain_ca3_pole_identity
from ziwago.organism.trainer_handoff import data_sha256


def _memory():
    h = Hippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64,n_replay_batch=2),seed=7)
    g = torch.Generator().manual_seed(7)
    for i in range(2):
        e = torch.randn(1,16,generator=g)
        d = h.dg_code(e)
        a = torch.relu(d @ h.w_dg_ca3.T)
        h.store_episode(e,d,a,.5,.1,language_payload={'query':torch.ones(64),'target_ids':[10,11],'key':str(i)})
    return h


def _sha(owner):
    return data_sha256(export_runtime_tree(owner))


def test_read_only_swr_never_invokes_either_writer_or_changes_weights():
    h = _memory()
    reference = load_runtime_tree(None, export_runtime_tree(h))
    before = h.w_ca3_seq.clone()
    writes, language, report = [], [], {}
    result = h.swr_replay(lambda *args: writes.append(args),learn=False,
                          language_replay_write=lambda *args:language.append(args),
                          transition_report=report)
    assert result == reference.swr_replay(learn=True)
    assert not writes and not language
    assert torch.equal(h.w_ca3_seq,before)
    assert h._dbg_replayed == result
    assert report == {'policy':'legacy','eligible':0,'accepted':0,'skipped':0}


@pytest.mark.parametrize('bad', [dict(adenosine=float('nan')),dict(ach=float('nan')),
    dict(swr_adenosine_threshold=float('inf')),dict(swr_ach_max=float('nan')),
    dict(swr_adenosine_threshold=-.1),dict(ach=-1.),dict(direction='sideways')])
def test_invalid_sleep_gate_rejected_before_learning_or_report(bad):
    h = _memory()
    writes, report = [], {'old':1}
    old = _sha(h)
    kw = dict(adenosine=.9,ach=.2,rem=False,transition_report=report)
    kw.update(bad)
    with pytest.raises(ValueError):
        h.sleep_cycle(lambda *args:writes.append(args),**kw)
    assert _sha(h) == old and not writes and report == {'old':1}


def test_legacy_invalid_language_payload_is_not_swr_admission():
    h = _memory()
    # Simulate legacy malformed records which predate admission validation.
    h.episodes[0][5]['query'].fill_(float('nan'))
    h.episodes[1][5]['target_ids'] = [-1]
    assert all(not valid_language_replay_payload(e[5]) for e in h.episodes)
    calls = []
    out = h.sleep_cycle(adenosine=.9,ach=.2,rem=False,
                        language_replay_write=lambda *a:calls.append(a))
    assert not out['swr_gate_open'] and not calls
    assert out['swr_skipped_reason'] == 'no_language_replay_targets'
    assert out['swr_language_target_episodes'] == 0


@pytest.mark.parametrize('fault', ['CA3 width','batch','NaN query','negative token','nonfinite error','negative uncertainty','dtype'])
def test_invalid_new_episode_does_not_mutate_memory_or_index(fault):
    h = _memory()
    e,d,a = [x.clone() for x in h.episodes[0][:3]]
    payload = {'query':torch.ones(64),'target_ids':[10,11],'key':'new'}
    error,uncertainty = .2,.1
    if fault == 'CA3 width': a = a[:,:7]
    elif fault == 'batch': a = a.repeat(2,1)
    elif fault == 'NaN query': payload['query'].fill_(float('nan'))
    elif fault == 'negative token': payload['target_ids'] = [10,-1,11]
    elif fault == 'nonfinite error': error = float('inf')
    elif fault == 'negative uncertainty': uncertainty = -.1
    elif fault == 'dtype': a = a.double()
    before = _sha(h)
    with pytest.raises(ValueError):
        h.store_episode(e,d,a,error,uncertainty,language_payload=payload)
    assert _sha(h) == before


def test_single_vector_episode_has_explicit_batch_axis_before_replay():
    h = _memory()
    e,d,a = [x.squeeze(0) for x in h.episodes[0][:3]]
    assert h.store_episode(e,d,a,.2,.1)
    assert h.episodes[-1][2].shape == (1,64)
    assert len(h.swr_replay(direction='reverse')) == 2


def test_legacy_wrong_ca3_width_fails_before_swr_callbacks_and_writes():
    h = _memory()
    e = h.episodes[0]
    h.episodes[0] = (*e[:2],e[2][:,:7],*e[3:])
    before = _sha(h)
    writes = []
    with pytest.raises(ValueError,match='CA3'):
        h.swr_replay(cortical_write=lambda *a:writes.append(a))
    assert not writes and _sha(h) == before


def test_legacy_epoch_alignment_before_store_and_replay():
    h = _memory()
    e,d,a = h.episodes[0][:3]
    h.episode_epochs = [3]  # missing legacy last row
    assert h.store_episode(e,d,a,.2,.1)
    assert h.episode_epochs == [3,0,0]
    h.episode_epochs.append(99)  # surplus stale metadata
    h.swr_replay(learn=False)
    assert h.episode_epochs == [3,0,0]


@pytest.mark.parametrize('token_ids', [[2**40],[10,-1,11],[1.2],[True],['2']])
def test_invalid_trace_tokens_cannot_grow_or_replace_trace(token_ids):
    r = readout_with_episode()
    for method in (r.upsert_episode_trace,r.register_episode_trace):
        before = _sha(r)
        with pytest.raises(ValueError):
            method(0,token_ids)
        assert _sha(r) == before
    r.upsert_episode_trace(0,[10,11])
    before = _sha(r)
    with pytest.raises(ValueError):r.register_episode_trace(0,token_ids)
    assert _sha(r) == before and r.episode_trace(0)==[10,11]


def test_trace_must_reference_existing_pole_and_normal_trace_stays_exact():
    r = readout_with_episode()
    before = _sha(r)
    with pytest.raises(ValueError,match='stored CA3 pole'):
        r.upsert_episode_trace(2,[1,2])
    assert _sha(r) == before
    assert r.register_episode_trace(0,[10,11]) == 'unique'
    expected = torch.full((1,r.max_pos),-1,dtype=torch.int32)
    expected[0,:2] = torch.tensor([10,11],dtype=torch.int32)
    assert torch.equal(r.w_episode_trace,expected)
    assert r.w_episode_trace_len.tolist()==[2]
    assert r.register_episode_trace(0,[10,11])=='unique'
    assert r.register_episode_trace(0,[11,10])=='ambiguous'
    assert r.episode_trace(0)==[]


def test_pruned_pole_removes_stale_current_receipts():
    r = readout_with_episode()
    r.last_top_pole_idx=0;r.last_top_pole_resonance=.5;r.last_top_pole_salience=1.5
    r.last_consolidated_boost_applied=True
    org=SimpleNamespace(dendritic_plateau_readout=r,last_selected_ca3_pole_indices=[0],
                        last_selected_ca3_pole_saliences=[1.5],last_selected_ca3_pole_resonances=[.5])
    retain_ca3_pole_identity(org,[])
    assert r.last_top_pole_idx==-1 and r.last_top_pole_resonance==0.
    assert r.last_top_pole_salience==1. and not r.last_consolidated_boost_applied
    assert org.last_selected_ca3_pole_indices==org.last_selected_ca3_pole_saliences==org.last_selected_ca3_pole_resonances==[]
    # Empty-bank lookup must clear prior salience even if no pruning helper ran.
    r.last_top_pole_salience=1.5
    r.clean_up_stimulus_in_ca3_attractor(torch.ones(64))
    assert r.last_top_pole_salience==1.


def test_closed_theta_gate_does_not_compute_unconsumed_modality_codes(monkeypatch):
    d=DualHippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64), input_dim=16, seed=3)
    q=torch.ones(1,16)
    d.theta.mark_retrieved()
    def forbidden(*args,**kwargs):raise AssertionError('unconsumed modality encoding')
    monkeypatch.setattr(d.episodic,'modality_codes',forbidden)
    out=d.verify(q,theta_gate=True)
    assert not out['theta_gate']['allowed'] and not out['recalled_episode_ids']
    assert out['ppr_status']=='no_seed'
