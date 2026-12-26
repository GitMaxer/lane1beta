"""Readout/control boundary regressions, without activating disconnected gates."""
from contextvars import copy_context
import itertools

import pytest
import torch

from ziwago.action.basal_ganglia import BasalGanglia
from ziwago.consciousness.attention_schema import AttentionSchema
from ziwago.consciousness.meta_head import MetaHead
from ziwago.consciousness.workspace import GlobalWorkspace
from ziwago.config import (AttentionSchemaCfg, BasalGangliaCfg, MetaHeadCfg,
                           USSynapseCfg, WorkspaceCfg)
from ziwago.core.local_credit_hooks import ACTIVE
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.emotion.limbic import LimbicSystem
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.scco.local_credit import LocalCredit
from ziwago.thalamus.relay import ThalamusFO, ThalamicHO
from ziwago.thalamus.trn import TRN


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize('operation', ['commit', 'abort'])
def test_local_credit_wrong_copied_context_does_not_consume_original_scope(operation):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.), seed=31)
    credit = LocalCredit([syn], [0])
    token = credit.begin(0, 0, [0])
    scope = credit._scope
    pending = credit.pending
    ledger = credit.ledger
    if operation == 'commit':
        syn.learn(torch.ones(1,2)*.4, torch.ones(1,3), torch.ones(1,2), 1.)
    def finish():
        if operation == 'commit':
            return credit.commit(token, 1, .5, [0])
        return credit.abort(token, 1, [0])
    try:
        with pytest.raises(RuntimeError, match='wrong observation context'):
            copy_context().run(finish)
        assert credit.pending is pending and credit.ledger is ledger
        assert credit._scope is scope and ACTIVE.get() is pending[3]
        finish()
        assert credit.pending is None and ACTIVE.get() is None
    finally:
        # Also clean the original context if this test is run as a negative
        # control against the old implementation that loses its ticket.
        if ACTIVE.get() is not None:
            ACTIVE.reset(scope)


def test_workspace_overflowed_finite_norm_preserves_direction_and_ignition():
    cfg = WorkspaceCfg(d_gw=4, n_slots=1, retrieval_steps=1)
    a,b = GlobalWorkspace(cfg),GlobalWorkspace(cfg)
    normal = torch.tensor([1.,0.,0.,0.])
    giant = torch.tensor([torch.finfo(torch.float32).max,0.,0.,0.])
    oa = a.compete([normal], ne=.3)
    ob = b.compete([giant], ne=.3)
    assert oa.ignition == ob.ignition and oa.ignition > .5
    torch.testing.assert_close(ob.broadcast, oa.broadcast, rtol=0, atol=0)
    assert float(ob.broadcast.norm()) > 0.


def test_workspace_phase_conversion_overflow_rejected_before_updates():
    gw=GlobalWorkspace(WorkspaceCfg(d_gw=4,n_slots=2))
    before=digest(gw)
    with pytest.raises(ValueError,match='lfp_phases'):
        gw.compete([torch.ones(4),torch.zeros(4)],ne=.5,lfp_phases=[1e300,0.])
    assert digest(gw)==before


def test_ast_focus_runner_up_unique_and_stable_for_all_current_ties():
    ast=AttentionSchema(AttentionSchemaCfg(d_schema=8,n_modules=5))
    for mask in itertools.product((0.,1.), repeat=5):
        ast.state.zero_();ast.w_pred.zero_()
        ast.w_pred[:,0]=torch.tensor(mask)
        out=ast.step(1.,0.,0.,0.,learn=False)
        expected=sorted(range(5),key=lambda i:(-mask[i],i))
        assert (out.focus,out.runner_up)==tuple(expected[:2])


@pytest.mark.parametrize('n', [1,0,6])
def test_ast_invalid_named_module_geometry_rejected(n):
    with pytest.raises(ValueError, match='named modules'):
        AttentionSchema(AttentionSchemaCfg(n_modules=n))


@pytest.mark.parametrize('bad', [torch.tensor([[float('nan'),0.,0.]]), torch.ones(1,2),torch.ones(3)])
def test_fo_invalid_input_does_not_consume_boundary_or_spindle_marker(bad):
    fo=ThalamusFO(3);fo.mark_phrase_boundary();fo.spindle(25)
    before=digest(fo)
    with pytest.raises(ValueError,match='FO input'):
        fo.step(bad,ach=.4,ne=.3)
    assert digest(fo)==before
    fo.step(torch.ones(1,3),ach=.4,ne=.3)
    assert fo.telemetry['boundary_burst'] and fo.telemetry['spindle_applied']


@pytest.mark.parametrize('name', ['ach','ne'])
def test_fo_nonfinite_modulator_rejected_before_marker_consumption(name):
    fo=ThalamusFO(3);fo.mark_phrase_boundary();before=digest(fo)
    kwargs=dict(ach=.4,ne=.3);kwargs[name]=float('nan')
    with pytest.raises(ValueError,match='modulators'):
        fo.step(torch.ones(1,3),**kwargs)
    assert digest(fo)==before


@pytest.mark.parametrize('name,bad', [('l6_drive',torch.tensor([float('nan'),0.,0.])),
                                      ('l6_drive',torch.ones(1)),
                                      ('sensory_drive',torch.full((3,),float('inf'))),
                                      ('ast_priority',torch.tensor([1.,float('nan'),1.])),
                                      ('vigilance',float('nan'))])
def test_trn_invalid_inputs_do_not_mutate_slow_feedback_state(name,bad):
    trn=TRN(3);before=digest(trn)
    kwargs=dict(l6_drive=torch.ones(3),sensory_drive=torch.ones(3),ast_priority=torch.ones(3),vigilance=.5)
    kwargs[name]=bad
    with pytest.raises(ValueError,match=name):trn.step(**kwargs)
    assert digest(trn)==before


@pytest.mark.parametrize('kwargs', [{'bg_release':float('nan')},{'bg_release':1.2},
                                   {'bg_release':-1.},{'lfp_coherence':float('inf')}])
def test_ho_invalid_gate_does_not_change_open_gate_or_winners(kwargs):
    ho=ThalamicHO(3,2);before=digest(ho)
    with pytest.raises(ValueError,match='HO release'):
        ho.step(torch.ones(1,3),**dict({'bg_release':.8}, **kwargs))
    assert digest(ho)==before


@pytest.mark.parametrize('name', ['free_energy','intrinsic_rpe','atp_mean','ext_reward'])
def test_limbic_nonfinite_drives_do_not_change_association_or_history(name):
    limbic=LimbicSystem(4,3,n_bla=4);before=digest(limbic)
    kwargs=dict(free_energy=.2,intrinsic_rpe=.5,atp_mean=.7,ext_reward=.3);kwargs[name]=float('nan')
    with pytest.raises(ValueError,match=name):
        limbic.step(torch.ones(4),torch.ones(3),**kwargs)
    assert digest(limbic)==before


@pytest.mark.parametrize('name,vector', [('x_thal',torch.tensor([float('nan'),0.,0.,0.])),
                                        ('s_pfc',torch.full((3,),float('inf'))),
                                        ('learning_context',torch.tensor([1.,float('nan'),0.,0.]))])
def test_limbic_bad_features_rejected_before_sensory_history_update(name,vector):
    limbic=LimbicSystem(4,3,n_bla=4);before=digest(limbic)
    kwargs=dict(x_thal=torch.ones(4),s_pfc=torch.ones(3),free_energy=.2,intrinsic_rpe=.5,atp_mean=.7)
    kwargs[name]=vector
    with pytest.raises(ValueError,match=name):limbic.step(**kwargs)
    assert digest(limbic)==before


@pytest.mark.parametrize('name', ['ox','ado','ht','da_d2_shift','meta_threshold_boost'])
def test_legacy_bg_nonfinite_context_modulator_before_reinit_or_accumulation(name):
    bg=BasalGanglia(BasalGangliaCfg(n_actions=3));before=digest(bg)
    kwargs=dict(ox=.5,ado=.2,ht=.3);kwargs[name]=float('nan')
    with pytest.raises(ValueError,match=name):bg.step(torch.ones(5),**kwargs)
    assert digest(bg)==before and bg._context_dim is None


@pytest.mark.parametrize('name', ['r','da','ado'])
def test_legacy_bg_nonfinite_reward_does_not_consume_committed_action(name):
    bg=BasalGanglia(BasalGangliaCfg(n_actions=3,a0=.1,k_stn=0.,sigma_ddm=0.,leak=0.))
    bg.w_go.zero_();bg.w_nogo.zero_();bg.w_go[0,0]=1.
    ctx=torch.tensor([1.,0.,0.]);assert bg.step(ctx,ox=0.,ado=0.,ht=0.).decided
    before=digest(bg)
    kwargs=dict(r=.5,da=.3,ado=.1);kwargs[name]=float('nan')
    with pytest.raises(ValueError,match='reward' if name=='r' else name):bg.reward(ctx_mean=ctx,**kwargs)
    assert digest(bg)==before and bg._last_action==0
    bg.reward(.5,ctx,.3,.1)
    assert bg._last_action is None


def test_meta_invalid_ensemble_and_negative_loss_fail_before_any_state_update():
    cfg=MetaHeadCfg(d_hidden=4,n_ensemble=0);head=MetaHead(cfg,d_gw=4)
    before=digest(head)
    with pytest.raises(ValueError,match='n_ensemble'):head.step(torch.ones(4),[torch.ones(4)],.3)
    assert digest(head)==before
    cfg.n_ensemble=2;before=digest(head)
    with pytest.raises(ValueError,match='actual_error'):head.step(torch.ones(4),[torch.ones(4)],-.2)
    assert digest(head)==before


def test_completed_local_credit_observer_is_inert_in_existing_copied_context():
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=31)
    credit=LocalCredit([syn],[0]);token=credit.begin(0,0,[0])
    stale_context=copy_context();observer=credit.pending[3]
    credit.abort(token,1,[0]);assert ACTIVE.get() is None
    assert not observer.owns(syn)
    calls=observer.calls
    stale_context.run(syn.learn,torch.ones(1,2),torch.ones(1,3),torch.ones(1,2),1.)
    assert observer.calls==calls
    new_token=stale_context.run(credit.begin,1,1,[0])
    stale_context.run(credit.abort,new_token,2,[0])
    assert stale_context.run(ACTIVE.get) is None
