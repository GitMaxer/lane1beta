import copy
import pytest,torch
from tools.probes.deep_research_v_native_continual import make_core
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.native_revision import NativeRevisionJournal,owner_sha256,append_native_revision
from ziwago.research.versioned_sleep import VersionedReplayGate,run_native_sleep_window
from ziwago.organism.trainer_handoff import data_sha256


def fixture():
    c=make_core(293);c.life.hippo=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64,n_replay_batch=2),input_dim=64,seed=293);d=c.life.hippo
    q=(torch.arange(64)>=32).float();ec=torch.ones(1,32);dg=d.episodic.dg_code(ec,track_usage=False);j=NativeRevisionJournal()
    for i in range(2):
        c.dendritic_plateau_readout._ensure_token_col(17+i)
        j,_=append_native_revision(d,j,expected_journal_sha256=j.sha256(),expected_owner_sha256=owner_sha256(d),semantic_key=('s','r','scope'),
            version_id=f'v{i}',valid_from=i,valid_to=None,recorded_at=i+1,supersedes='v0' if i else None,ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),
            language_payload={'query':q,'target_ids':[17+i],'key':f'rec{i}'},chronology=dict(source_sha256='ab'[i]*64,trajectory_id='observation',step=0,tick=i,previous_tick=None))
    return c,j


def test_real_native_sleep_writer_filters_current_preserving_selected_window():
    c,j=fixture();saved=c.export_runtime_state();before=data_sha256(saved)
    all_=run_native_sleep_window(c,j,valid_at=1,known_at=2,policy='all')
    c.load_runtime_state(saved,remove_missing_attributes=True)
    assert data_sha256(c.export_runtime_state())==before
    gated=run_native_sleep_window(c,j,valid_at=1,known_at=2)
    assert all_['selected_ids']==gated['selected_ids'] and all_['attempted']==2
    assert all_['writer_calls']==2 and gated['writer_calls']==gated['stats']['apical_replay_updates']==1
    assert [r['native_episode_id'] for r in gated['rows'] if r['writer_called']]==[1]
    assert gated['physical_organism_ticks']==0 and gated['transitions']['accepted']==0
    assert gated['protected_weights_unchanged']
    c.load_runtime_state(saved,remove_missing_attributes=True)
    blocked=run_native_sleep_window(c,j,valid_at=1,known_at=2,adenosine=0.)
    assert not blocked['gate_open'] and blocked['writer_calls']==blocked['attempted']==0


def test_gate_refuses_forgery_duplicate_and_historical_clock():
    c,j=fixture();h=c.life.hippo;calls=[]
    gate=VersionedReplayGate(h,j,lambda payload,error:calls.append(payload['target_ids']),valid_at=1,known_at=1)
    old,new=[p[5] for p in h.episodic.episodes]
    with pytest.raises(ValueError,match='unbound'):gate(copy.deepcopy(old),.1)
    gate(old,.1);gate(new,.1);assert calls==[[17]]
    with pytest.raises(ValueError,match='repeated'):gate(old,.1)


def test_native_writer_failure_rolls_back_whole_research_receiver(monkeypatch):
    c,j=fixture();ro=c.dendritic_plateau_readout;before=data_sha256(c.export_runtime_state());actual=ro.imprint_apical_replay
    def fail(*a,**kw):
        actual(*a,**kw);raise RuntimeError('failure after apical writer')
    monkeypatch.setattr(ro,'imprint_apical_replay',fail)
    with pytest.raises(RuntimeError,match='failure after apical'):run_native_sleep_window(c,j,valid_at=1,known_at=2)
    assert data_sha256(c.export_runtime_state())==before


def test_seeded_priority_keeps_native_window_and_restores_hook():
    c,j=fixture();saved=c.export_runtime_state();before=data_sha256(saved)
    seeded=run_native_sleep_window(c,j,valid_at=1,known_at=2,policy='current_seeded')
    assert seeded['seed_receipt']['mode']=='current_version_seed' and seeded['seed_receipt']['eligible_seeds']==1
    assert 1 in seeded['selected_ids'] and seeded['writer_calls']==1
    assert '_prepare_swr_replay' not in vars(c.life.hippo.episodic)
    c.load_runtime_state(saved,remove_missing_attributes=True)
    assert data_sha256(c.export_runtime_state())==before
    matched=run_native_sleep_window(c,j,valid_at=1,known_at=2,policy='matched_seeded',allow_ids=(0,))
    assert matched['selected_ids']==seeded['selected_ids'] and matched['writer_calls']==1
    assert any(r['writer_called'] and not r['current'] for r in matched['rows'])
    assert '_prepare_swr_replay' not in vars(c.life.hippo.episodic)
