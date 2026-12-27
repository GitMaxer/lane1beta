"""Actual integrated CPU language owner, pending receipt and event provenance."""
from __future__ import annotations

import copy
import random
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round05_native_response import fixture
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import SpikingLanguageLoop, _PREDICTIONS, without_prediction_credit


@pytest.fixture(autouse=True)
def isolated_rng():
    states=(random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.get_num_threads())
    torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(states[0]);np.random.set_state(states[1]);torch.random.set_rng_state(states[2]);torch.set_num_threads(states[3])


def owner(*,telemetry=True,population=False):
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    if population:
        c.spiking_language_loop=SpikingLanguageLoop(c.moe_cortex,seed=20,collect_telemetry=telemetry)
        c.spiking_language_loop.ensure_tokens(list(range(32)))
    c.spiking_language_loop.learning_enabled=True;c.set_collect_telemetry(telemetry)
    for i in range(32):c.dendritic_plateau_readout._ensure_token_col(i)
    return c,c.spiking_language_loop


def present(c,*,onset=True,plastic=True):
    out=c.life.present(c,torch.ones(64)*.1,plastic_override=plastic,
                       hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=onset
    return out


def pending():
    c,l=owner();out=present(c);l.predict(out,l.token_ids)
    assert l.last_spike_nonzero and l in _PREDICTIONS
    return c,l,out


def digest(c):return data_sha256(c.export_runtime_state())


def test_rejected_new_prediction_preserves_valid_pending_native_receipt():
    c,l,out=pending();receipt=_PREDICTIONS[l];before=digest(c)
    bad=copy.copy(out);bad.language_onset=None
    with pytest.raises(ValueError,match='language_onset'):l.predict(bad,l.token_ids)
    assert digest(c)==before and _PREDICTIONS[l] is receipt
    assert l.learn(out,1,l.token_ids)['updated'] and l not in _PREDICTIONS


def test_consumed_native_forward_cannot_issue_unusable_new_teaching_receipt():
    c,l,out=pending();assert l.learn(out,1,l.token_ids)['updated']
    before=digest(c)
    with pytest.raises(ValueError,match='already consumed'):l.predict(out,l.token_ids)
    assert l not in _PREDICTIONS and digest(c)==before
    # Explicit read-only observation is still allowed, not a second lesson.
    with without_prediction_credit(l):l.predict(out,l.token_ids)
    assert l not in _PREDICTIONS


@pytest.mark.parametrize('which',['axis','vocabulary','public_training'])
def test_owner_mutation_refuses_valid_pending_credit_before_writes(which):
    c,l,out=pending();receipt=_PREDICTIONS[l];before=digest(c)
    with pytest.raises(RuntimeError,match='outstanding SLL prediction credit'):
        if which=='axis':l.set_decoder_axis(torch.eye(l.d_features)[0])
        elif which=='vocabulary':l.ensure_tokens([999])
        else:c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('real-cpu',[1,3],[1,2])],training_modules=['spiking'])
    assert digest(c)==before and _PREDICTIONS[l] is receipt
    assert l.learn(out,1,l.token_ids)['updated'] and l not in _PREDICTIONS


def test_vocabulary_no_op_is_compatible_with_pending_credit():
    c,l,out=pending();before=digest(c);receipt=_PREDICTIONS[l]
    l.ensure_tokens(l.token_ids)
    assert digest(c)==before and _PREDICTIONS[l] is receipt
    assert l.learn(out,1,l.token_ids)['updated']


def test_supervised_step_admits_gain_before_actual_callback_ticks_or_vocabulary_growth():
    c,l=owner();before=digest(c);callbacks=[]
    def cortical(x):
        callbacks.append(int(c.chemistry.tick));return present(c)
    with pytest.raises(ValueError,match='task_modulation must be finite'):
        l.step(torch.ones(64)*.1,[*l.token_ids,999],target_token=999,learn=True,
               task_modulation=float('nan'),cortical_step=cortical)
    assert digest(c)==before and not callbacks and l not in _PREDICTIONS


def test_unscored_population_lesson_cannot_invalidate_unrelated_pending_owner():
    c,l=owner(population=True);first=present(c);second=present(c,onset=False)
    l.predict(first,l.token_ids);receipt=_PREDICTIONS[l];before=digest(c)
    with pytest.raises(RuntimeError,match='outstanding SLL prediction credit'):
        l.learn(second,1,l.token_ids)
    assert digest(c)==before and _PREDICTIONS[l] is receipt
    assert l.learn(first,1,l.token_ids)['updated']


def test_native_credit_pins_current_winner_count_receipt():
    c,l,out=pending();old_count=l.last_mesh_winner_count
    l.last_mesh_winner_count=old_count+1
    before=digest(c);receipt=_PREDICTIONS[l]
    with pytest.raises(ValueError,match='Changed weights'):l.learn(out,1,l.token_ids)
    assert digest(c)==before and _PREDICTIONS[l] is receipt
    l.last_mesh_winner_count=old_count
    assert l.learn(out,1,l.token_ids)['updated']


def test_telemetry_off_keeps_real_final_source_count_and_scored_credit_receipt():
    c,l=owner(telemetry=False);out=present(c)
    winners=sum(int((f.mesh_final_source>=0).sum()) for f in out.zone_event_frames)
    assert winners>0
    l.predict(out,l.token_ids)
    assert l.last_spike_nonzero and l.last_mesh_winner_count==winners
    result=l.learn(out,1,l.token_ids)
    assert result['updated'] and result['mesh_winner_count']==winners
    _,receipt=c._language_credit_receipt('id',[],1,torch.ones(64)/8,out,result)
    assert receipt['mesh_event_available'] is True and receipt['loss_status']=='scored'


def test_public_telemetry_off_wave_reports_actual_scored_positions():
    c,l=owner(telemetry=False)
    r=c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('real-cpu',[1,3],[1,2])],training_modules=['spiking'])
    receipts=r['pair_training_statuses'][0]['token_credit_receipts']
    assert r['spiking_token_updates']==3 and r['spiking_eventless_tokens']==0
    assert r['spiking_mesh_winner_tokens']==3 and r['spiking_mesh_winner_count']>0
    assert len(receipts)==3 and all(x['loss_status']=='scored' and x['mesh_event_available'] for x in receipts)
    assert l not in _PREDICTIONS


def test_genuinely_eventless_native_learning_consumes_receipt_but_updates_no_weights():
    c,l=owner(telemetry=False)
    for col in c.moe_cortex.columns:col.pyr.theta.copy_(col.pyr.theta_base+1e6)
    out=present(c,plastic=False);assert not any(bool((f.mesh_final_source>=0).any()) for f in out.zone_event_frames)
    scores=l.predict(out,l.token_ids);assert not scores.any() and l in _PREDICTIONS
    before=digest(c);updates=l.total_updates
    result=l.learn(out,1,l.token_ids)
    assert result['loss'] is None and result['loss_status']=='eventless' and result['updated'] is False
    assert result['mesh_winner_count']==0 and l.total_updates==updates
    assert l not in _PREDICTIONS and digest(c)==before


def test_successful_new_native_forward_retains_existing_replacement_contract():
    c,l,first=pending();second=present(c,onset=False)
    l.predict(second,l.token_ids)
    with pytest.raises(RuntimeError,match='latest full prediction'):l.learn(first,1,l.token_ids)
    assert l.learn(second,1,l.token_ids)['updated'] and l not in _PREDICTIONS
