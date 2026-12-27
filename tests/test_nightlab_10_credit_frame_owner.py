"""Actual multi-tick credit must agree with the captured physical afferent."""
from dataclasses import replace
import random

import numpy as np
import pytest
import torch

from test_night02_mesh_recovery_exposure import native_fixture, route_windows
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure
from ziwago.organism.trainer_handoff import data_sha256


def _sha(c):
    return data_sha256(c.export_runtime_state())


@pytest.fixture(autouse=True)
def seed_and_restore():
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.get_num_threads())
    random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1])
        torch.set_rng_state(state[2]);torch.set_num_threads(state[3])


def _dwell():
    c=native_fixture();out,_,_,cue=route_windows(c,([0,1],[1,2]))
    assert [f.tick_id for f in out.zone_event_frames]==[1,2]
    assert out.active_expert_ids==[0,1,2]
    return c,out,cue


@pytest.mark.parametrize('cid',[0,1,2])
def test_same_clock_credit_cannot_use_overwritten_last_active_afferent(cid):
    c,out,cue=_dwell();l=c.life
    l.cfg.replay_capacity=1;l.record_credit(c,cue,out,.3)
    current=c.moe_cortex.columns[cid]._last_x_ff
    expected=[f.zone_afferents[cid] for f in out.zone_event_frames if cid in f.active_zone_ids][-1]
    assert torch.equal(expected,current)
    # This includes the earlier-only zone0. Retaining full physical receipts
    # should reject changed mutable buffers even without another clock tick.
    current.add_(1.)
    before=_sha(c)
    with pytest.raises(ValueError,match='captured physical afferent'):
        l.record_credit(c,cue,out,.5,store_hippocampus=True)
    assert _sha(c)==before and len(l.replay)==1 and l.replay_evictions==0


def test_foreign_same_clock_multi_tick_receipt_cannot_launder_afferent_credit():
    c,out,cue=_dwell()
    other=native_fixture()
    # Actual different physical stimulus with identical clock and route IDs.
    for route in ([0,1],[1,2]):
        other.life.present(other,-cue,route_lock_ids=route)
    assert c.chemistry.tick==other.chemistry.tick==2
    assert not torch.equal(other.moe_cortex.columns[0]._last_x_ff,
                           out.zone_event_frames[0].zone_afferents[0])
    before=_sha(other)
    with pytest.raises(ValueError,match='captured physical afferent'):
        other.life.record_credit(other,cue,out,.5,store_hippocampus=True)
    assert _sha(other)==before


def test_explicit_malformed_native_afferent_frame_never_falls_back_to_live_buffer():
    c,out,cue=_dwell();f0,f1=out.zone_event_frames
    broken=replace(out,zone_event_frames=(replace(f0,zone_afferents=f0.zone_afferents[1:]),f1))
    before=_sha(c)
    with pytest.raises(ValueError,match='captured physical afferent'):
        c.life.record_credit(c,cue,broken,.5)
    assert _sha(c)==before


def test_last_active_capture_ordinary_and_missing_capture_compatibility():
    c,out,cue=_dwell()
    c.life.record_credit(c,cue,out,.3)
    rows=c.life.replay[-1]['columns']
    for row in rows:
        f=next(f for f in reversed(out.zone_event_frames) if row['id'] in f.active_zone_ids)
        assert torch.equal(row['pre'],f.zone_afferents[row['id']].flatten())
    # Optional capture is not assumed to be available for archived callers.
    legacy=replace(out,zone_event_frames=tuple(replace(f,zone_afferents=None)
                                               for f in out.zone_event_frames))
    c.life.record_credit(c,cue,legacy,.3)
    for a,b in zip(rows,c.life.replay[-1]['columns']):
        assert a['id']==b['id'] and torch.equal(a['pre'],b['pre'])


def test_native_language_presentation_never_queues_different_finite_cue(tiny):
    c=configure(tiny,True)
    q=c.compute_stimulus_vec64(c.encode_text('What neurons'))
    _,_,out,_=c._language_token_distribution(q,[],0,use_tdr=False)
    assert isinstance(out.presented_input,torch.Tensor)
    cue=out.presented_input.detach().clone()
    c.life.record_credit(c,cue,out,.5)
    assert torch.equal(c.life.replay[-1]['cue'],cue)
    before=_sha(c)
    with pytest.raises(ValueError,match='presented input'):
        c.life.record_credit(c,cue+1.,out,.5,store_hippocampus=True)
    assert _sha(c)==before


def test_lossless_widened_capture_and_real_cpu_autocast_have_exact_admission():
    with torch.autocast('cpu',dtype=torch.bfloat16):
        c,out,cue=_dwell()
        # Observed and live native afferents are FP32 in this real autocast fixture.
        for cid in out.active_expert_ids:
            f=next(f for f in reversed(out.zone_event_frames) if cid in f.active_zone_ids)
            assert f.zone_afferents.dtype==c.moe_cortex.columns[cid]._last_x_ff.dtype==torch.float32
        c.life.record_credit(c,cue,out,.3)
        widened=replace(out,zone_event_frames=tuple(
            replace(f,zone_afferents=f.zone_afferents.double()) for f in out.zone_event_frames))
        c.life.record_credit(c,cue,widened,.3)
    for a,b in zip(c.life.replay[-2]['columns'],c.life.replay[-1]['columns']):
        assert a['id']==b['id'] and torch.equal(a['pre'],b['pre'])


def test_narrowed_capture_cannot_certify_arbitrary_higher_precision_live_ownership():
    c,out,cue=_dwell();f0,f1=out.zone_event_frames
    # Narrowing collapses distinct FP32 values. The native observation no
    # longer supplies the precise live bytes, so it must not authorize them.
    narrowed=replace(out,zone_event_frames=(replace(f0,zone_afferents=f0.zone_afferents.bfloat16()),f1))
    original=c.moe_cortex.columns[0]._last_x_ff
    assert not torch.equal(original, f0.zone_afferents[0].bfloat16().float())
    before=_sha(c)
    with pytest.raises(ValueError,match='captured physical afferent'):
        c.life.record_credit(c,cue,narrowed,.3)
    assert _sha(c)==before


def test_lossless_hippocampus_only_dwell_never_stores_mutated_observed_spikes():
    c,out,cue=_dwell();l=c.life
    assert out.zone_event_frames[0].spikes_by_zone[0].count_nonzero()==0
    assert c.moe_cortex.columns[0]._last_s.count_nonzero()==0
    c.moe_cortex.columns[0]._last_s.add_(1.)
    before=_sha(c)
    payload={'query':torch.ones(64),'target_ids':[3],'key':'actual'}
    with pytest.raises(ValueError,match='captured physical spikes'):
        l.record_credit(c,cue,out,None,language_episode=payload,store_hippocampus=True)
    assert _sha(c)==before and not l.hippo.episodic.episodes


def test_ordinary_hippocampus_only_keeps_each_last_exposed_zone_spike_receipt():
    c,out,cue=_dwell();l=c.life
    payload={'query':torch.ones(64),'target_ids':[3],'key':'actual'}
    assert l.record_credit(c,cue,out,None,language_episode=payload,store_hippocampus=True)
    stored=l.hippo.episodic.episodes[-1][5]['cortical_traces']
    assert set(stored)==set(out.active_expert_ids)
    for cid,trace in stored.items():
        f=next(f for f in reversed(out.zone_event_frames) if cid in f.active_zone_ids)
        assert torch.equal(trace,f.spikes_by_zone[cid].mean(0))


def test_hippocampus_only_exposure_ids_cannot_alias_boolean_columns():
    c,out,cue=_dwell();l=c.life
    malformed=replace(out,active_expert_ids=[False,1,2])
    before=_sha(c)
    with pytest.raises(ValueError,match='exposure'):
        l.record_credit(c,cue,malformed,None,language_episode={
            'query':torch.ones(64),'target_ids':[3],'key':'actual'},store_hippocampus=True)
    assert _sha(c)==before and not l.hippo.episodic.episodes
