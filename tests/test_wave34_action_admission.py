"""Physical reward admission stays before irreversible local action credit."""
import random
import numpy as np
import pytest
import torch
from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256


def committed():
    random.seed(19); np.random.seed(19); torch.manual_seed(19)
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    life.training_active = True
    life.action_context = torch.ones(64) * .1
    life.action_evidence = torch.tensor([0., 0., 0., 0., 0., 0., 1.])
    for _ in range(life.cfg.decision_budget_ms):
        life.tick(core, life.action_context)
        if life.action_result['committed']:
            return core, life, life.action_result['decision_id']
    raise AssertionError('missing real physical decision')


@pytest.mark.parametrize('bad_field,bad_value', [('da_phasic',float('nan')),('ht',-1.),('ecb',float('nan'))])
def test_chemical_rejection_preserves_pending_ticket_and_exact_state(bad_field,bad_value):
    c,l,decision=committed()
    good=getattr(c.chemistry.s,bad_field)
    setattr(c.chemistry.s,bad_field,bad_value)
    before=data_sha256(c.export_runtime_state())
    weights=l.actions.w_v.clone()
    with pytest.raises(ValueError):
        l.settle(c,decision,1.)
    assert l.actions.pending['decision_id']==decision
    assert torch.equal(weights,l.actions.w_v)
    assert data_sha256(c.export_runtime_state())==before
    setattr(c.chemistry.s,bad_field,good)
    events=c.chemistry.reward_events
    assert l.settle(c,decision,1.)['consumed']
    assert c.chemistry.reward_events==events+1
    assert not l.settle(c,decision,1.)['consumed']
    assert c.chemistry.reward_events==events+1


def test_invalid_or_stale_action_never_delivers_reward(monkeypatch):
    c,l,decision=committed()
    calls=[]
    monkeypatch.setattr(c.chemistry,'reward',lambda rpe:calls.append(rpe))
    assert not l.settle(c,decision+1,1.)['consumed']
    with pytest.raises(ValueError):l.settle(c,decision,float('nan'))
    assert calls==[]
    result=l.settle(c,decision,1.,learn=False)
    assert result['consumed'] and not result['learned'] and calls==[result['rpe']]
    assert not l.settle(c,decision,1.)['consumed'] and len(calls)==1


def test_delayed_native_credit_cannot_use_another_inputs_afferent():
    c=tiny_core();c.enable_integrated_organism();l=c.life;l.training_active=True
    old=l.tick(c,torch.ones(64)*.1)
    cid=old.active_expert_ids[0];old_pre=c.moe_cortex.columns[cid]._last_x_ff.clone()
    later=l.tick(c,torch.ones(64)*-.7)
    assert not torch.equal(old_pre,c.moe_cortex.columns[cid]._last_x_ff)
    before=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match='current contiguous physical presentation'):
        l.record_credit(c,torch.ones(64)*.1,old,1.)
    assert before==data_sha256(c.export_runtime_state())
    l.record_credit(c,torch.ones(64)*-.7,later,1.)
    assert torch.equal(l.replay[-1]['columns'][0]['pre'],c.moe_cortex.columns[cid]._last_x_ff.flatten())


def test_current_dwell_retains_actual_union_and_rejects_bad_frame_sequence():
    from dataclasses import replace
    from ziwago.organism.integrated import IntegrationConfig
    c=tiny_core();c.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=3));l=c.life;l.training_active=True
    out=l.present(c,torch.ones(64)*.1)
    assert len(out.zone_event_frames)==3
    bad=replace(out,zone_event_frames=(out.zone_event_frames[0],out.zone_event_frames[2]))
    before=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match='contiguous'):
        l.record_credit(c,torch.ones(64),bad,1.)
    assert before==data_sha256(c.export_runtime_state())
    l.record_credit(c,torch.ones(64),out,1.)
    assert {row['id'] for row in l.replay[-1]['columns']}==set(out.active_expert_ids)
