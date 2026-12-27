"""Wave37 exact-orchestrator admission and durable receipt ownership."""
from copy import deepcopy
import random

import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def fixture():
    random.seed(41); np.random.seed(41); torch.manual_seed(41)
    c = tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1,replay_capacity=1))
    c.life.training_active = True
    return c


def sha(c):
    return data_sha256(c.export_runtime_state())


@pytest.mark.parametrize('name,value',[
    ('homeostasis_interval_ms',0),('replay_interval_ms',0),
    ('spike_reference_per_ms',0.),('current_reference',0.),
    ('baseline_load',float('nan')),('criticality_target',-.1),
    ('criticality_window',0),('broadcast_gain',float('nan')),
])
def test_mutated_integration_controls_reject_before_real_tick(name,value):
    c=fixture();l=c.life
    setattr(l.cfg,name,value); before=sha(c)
    with pytest.raises(ValueError,match=name if name != 'criticality_window' else 'window'):
        l.tick(c,torch.ones(64)*.1)
    assert l.torn_tick_report is None and sha(c)==before


@pytest.mark.parametrize('value',[0,True,2])
def test_present_rejects_invalid_duration_before_physical_write(value):
    c=fixture();l=c.life
    l.cfg.ticks_per_token=value
    if value == 2: l.cfg.max_step_ticks=1
    before=sha(c)
    with pytest.raises(ValueError):
        l.present(c,torch.ones(64)*.1)
    assert l.torn_tick_report is None and sha(c)==before


def credit_fixture():
    c=fixture();l=c.life
    cue=torch.ones(64)*.1; out=l.tick(c,cue)
    _,receipt=c._language_credit_receipt('episode/1',[5,8],9,cue,out,
        {'updated':True,'loss':.5,'mesh_winner_count':1,'predicted_before_update':7},
        address={'event_id':'event/1','window_offset':0,'cue_sites':['aaa','bbb']},
        episode_end=True)
    return c,cue,out,receipt


def test_replay_receipt_is_not_mutated_by_returned_training_report():
    c,cue,out,receipt=credit_fixture();l=c.life
    report=dict(receipt)
    l.record_credit(c,cue,out,.5,learning_receipt=receipt)
    before=sha(c); expected=deepcopy(l.replay[0]['learning_receipt'])
    report['prefix_ids'][0]=99
    report['cue_sites'].append('poison')
    assert l.replay[0]['learning_receipt']==expected
    assert sha(c)==before


@pytest.mark.parametrize('bad',["loss","status","target","prefix","locator","bool_loss"])
def test_scored_receipt_rejects_contradictory_evidence_without_eviction(bad):
    c,cue,out,receipt=credit_fixture();l=c.life
    l.record_credit(c,cue,out,.5,learning_receipt=receipt)
    loss=.5
    if bad=='loss': receipt['loss']=.7
    if bad=='status': receipt['loss_status']='eventless'
    if bad=='target': receipt['target_token_id']=-1
    if bad=='prefix': receipt['target_position']=7
    if bad=='locator': receipt['event_position']=4
    if bad=='bool_loss': loss=True
    before=sha(c)
    with pytest.raises(ValueError):
        l.record_credit(c,cue,out,loss,learning_receipt=receipt)
    assert l.replay_evictions==0 and sha(c)==before


def test_invalid_current_afferent_width_does_not_queue_later_sleep_fault():
    c,cue,out,receipt=credit_fixture();l=c.life
    l.record_credit(c,cue,out,.5,learning_receipt=receipt)
    col=c.moe_cortex.columns[out.active_expert_ids[0]]
    col._last_x_ff=col._last_x_ff.flatten()[:-1].clone()
    before=sha(c)
    with pytest.raises(ValueError,match='afferent'):
        l.record_credit(c,cue,out,.5,learning_receipt=receipt)
    assert l.replay_evictions==0 and sha(c)==before
