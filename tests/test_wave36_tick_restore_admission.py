"""Actual integrated owner snapshot admission and write barriers."""
import random
import numpy as np
import pytest
import torch
from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import TornOrganismTickError
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex import moe_cortex


def fixture():
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    core=tiny_core();core.enable_integrated_organism();core.life.training_active=True
    return core


@pytest.mark.parametrize('bad',['missing_root','bad_rng','bad_python','negative_numpy','numpy_wrap','root_tag','dangling_ref','missing_rng','empty_owner','wrong_geometry'])
def test_invalid_snapshot_admission_preserves_live_state_and_rng(bad):
    c=fixture();l=c.life;snap=l.export_tick_snapshot(c);l.tick(c,torch.ones(64)*.1)
    before=data_sha256(l.export_tick_snapshot(c))
    if bad=='missing_root':del snap['roots']['moe_cortex']
    if bad=='bad_rng':snap['torch_rng']=torch.tensor([1],dtype=torch.uint8)
    if bad=='bad_python':snap['python_rng']=(9,(),None)
    if bad=='negative_numpy':snap['numpy_rng']['keys'][0]=-1
    if bad=='numpy_wrap':snap['numpy_rng']['keys'][0]=2**32
    if bad=='root_tag':snap['roots']['chemistry']['__object__']='ziwago.organism.integrated:IntegratedOrganism'
    if bad=='dangling_ref':snap['roots']['moe_cortex']['attributes']['router']={'__object_ref__':99999}
    if bad=='missing_rng':del snap['python_rng']
    if bad=='empty_owner':snap['roots']['chemistry']['attributes']={}
    if bad=='wrong_geometry':snap['roots']['moe_cortex']['attributes']['n_columns']+=1
    with pytest.raises(ValueError):l.restore_tick_snapshot(c,snap)
    assert l.torn_tick_report is None
    assert c.chemistry.tick==1 and c.moe_cortex.global_clock_tick==1
    assert data_sha256(l.export_tick_snapshot(c))==before


def test_direct_restore_apply_failure_latches_and_blocks_all_resumed_writes(monkeypatch):
    c=fixture();l=c.life;snap=l.export_tick_snapshot(c);l.tick(c,torch.ones(64)*.1)
    orig=moe_cortex.load_runtime_tree;counter={'roots':0}
    def fail(current,state,*args,**kwargs):
        if current is c.chemistry:
            raise RuntimeError('injected partial direct restore')
        return orig(current,state,*args,**kwargs)
    monkeypatch.setattr(moe_cortex,'load_runtime_tree',fail)
    with pytest.raises(RuntimeError,match='injected partial'):
        l.restore_tick_snapshot(c,snap)
    assert l.torn_tick_report['contract']=='fail_stop_restore_failed'
    with pytest.raises(TornOrganismTickError):l.training_reward(c,1.)
    with pytest.raises(TornOrganismTickError):l.tick(c,torch.ones(64)*.1)
    monkeypatch.setattr(moe_cortex,'load_runtime_tree',orig)
    l.restore_tick_snapshot(c,snap)
    assert l.torn_tick_report is None and data_sha256(l.export_tick_snapshot(c))==data_sha256(snap)


def test_real_torn_tick_blocks_reward_replay_and_settlement_until_restore():
    c=fixture();l=c.life;l.action_context=torch.ones(64)*.1;l.action_evidence=torch.tensor([0.,0.,0.,0.,0.,0.,1.])
    for _ in range(l.cfg.decision_budget_ms):
        out=l.tick(c,l.action_context)
        if l.action_result['committed']:break
    assert l.action_result['committed']
    decision=l.action_result['decision_id'];healthy=l.export_tick_snapshot(c)
    def fail(*a,**kw):raise RuntimeError('failure after chemistry')
    l._update_limbic=fail
    with pytest.raises(RuntimeError,match='failure after chemistry'):
        l.tick(c,torch.ones(64)*.1)
    del l._update_limbic
    before=data_sha256(l.export_tick_snapshot(c))
    for operation in (lambda:l.training_reward(c,1.),lambda:l.record_credit(c,torch.ones(64),out,1.),lambda:l.settle(c,decision,1.)):
        with pytest.raises(TornOrganismTickError):operation()
        assert data_sha256(l.export_tick_snapshot(c))==before
    l.restore_tick_snapshot(c,healthy)
    assert data_sha256(l.export_tick_snapshot(c))==data_sha256(healthy)
    assert l.settle(c,decision,1.)['consumed']
