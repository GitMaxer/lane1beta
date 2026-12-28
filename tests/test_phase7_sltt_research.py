"""Detached PR19 SLTT control: optimizer update count and strict native receipt."""
from copy import deepcopy
from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F
from nightlab_native_fixtures import fixture
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.phase7_sltt_research import SLTTFullMeshTrainer,pack_native_frames,run_native


def capture():
    c=fixture(29,capacitance=.1,ff_strength=2.,dwell=3)
    l=SpikingLanguageLoop(c.moe_cortex,seed=30);c.spiking_language_loop=l;l.ensure_tokens(list(range(32)));l.learning_enabled=False
    m=SLTTFullMeshTrainer(c.moe_cortex.synaptic_mesh,l)
    out=c.life.present(c,torch.ones(64)*.1,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1])
    return c,m,out.zone_event_frames,torch.zeros(len(out.zone_event_frames),1,dtype=torch.long)


@pytest.mark.parametrize('bad',['fractional','gap','chem_tick','missing_chem','negative_weight','inactive_spike','nonfinite_spike','target_shape'])
def test_exact_receipt_rejects_malformed_native_frames(bad):
    c,m,frames,tgt=capture()
    try:
        frame=frames[0];frames=list(frames)
        if bad=='fractional':tgt=tgt.float()+.5
        if bad=='gap':frames[1]=replace(frames[1],tick_id=frames[1].tick_id+4)
        if bad=='chem_tick':frames[0]=replace(frame,chemistry=replace(frame.chemistry,tick_id=frame.tick_id+1))
        if bad=='missing_chem':frames[0]=replace(frame,chemistry=None)
        if bad=='negative_weight':frames[0]=replace(frame,zone_weights=-torch.ones_like(frame.zone_weights))
        if bad=='inactive_spike':frames[0]=replace(frame,active_zone_ids=())
        if bad=='nonfinite_spike':frames[0]=replace(frame,spikes_by_zone=torch.full_like(frame.spikes_by_zone,float('inf')))
        if bad=='target_shape':tgt=tgt.flatten()
        before=data_sha256(c.export_runtime_state())
        with pytest.raises(ValueError):pack_native_frames(frames,tgt)
        assert data_sha256(c.export_runtime_state())==before
    finally:c.close()


def test_accumulation_matches_independent_one_update_and_frozen_evaluation():
    c,m,frames,tgt=capture()
    try:
        packed=pack_native_frames(frames,tgt);args={k:packed[k] for k in ('spikes_seq','zone_weights_seq','targets','ach_seq','pe_seq')}
        original=deepcopy(m);before=m.evaluate_sequence(**args);anchor=data_sha256(c.export_runtime_state())
        opt=torch.optim.AdamW(original.parameters(),lr=.01);opt.zero_grad(set_to_none=True)
        state=torch.zeros(1,original.n_population);T=len(frames)
        for t in range(T):
            logits,state=original.step_sltt(packed['spikes_seq'][t],packed['zone_weights_seq'][t],state,ach=packed['ach_seq'][t],pe_mean=packed['pe_seq'][t]);assert not state.requires_grad
            (F.cross_entropy(logits,tgt[t])/T).backward()
        torch.nn.utils.clip_grad_norm_(original.parameters(),1.);opt.step()
        with torch.no_grad():original.projector.div_(original.projector.norm(dim=0,keepdim=True).clamp_min(1e-12))
        report=m.fit_sequence_sltt(**args,lr=.01,epochs=1,accumulate_ticks=True)
        assert report['optimizer_updates']==1 and report['mean_loss_before']==before['loss_mean']
        assert report['mean_loss_after']==m.evaluate_sequence(**args)['loss_mean']
        assert data_sha256(dict(m.state_dict()))==data_sha256(dict(original.state_dict()))
        assert data_sha256(c.export_runtime_state())==anchor
        before_candidate=data_sha256(dict(m.state_dict()))
        bad=dict(args,targets=torch.full_like(tgt,32))
        with pytest.raises(ValueError):m.fit_sequence_sltt(**bad,lr=.01,epochs=1,accumulate_ticks=True)
        assert data_sha256(dict(m.state_dict()))==before_candidate
    finally:c.close()


def test_native_disposable_sequence_cannot_be_confused_with_surrogate():
    row=run_native(29)
    assert row['events']>0 and row['surrogate_native_max_abs']>0.01
    assert all(x['status']=='NOT_ACCEPTED' for x in row['results'])
    low={x['accumulate_ticks']:x for x in row['results'] if x['lr']==.01}
    # The experimental matched sequence intentionally exposes the surrogate
    # ranking inversion; do not promote by surrogate loss alone.
    assert low[True]['mean_loss_after']<low[False]['mean_loss_after']
    assert low[True]['native_disposable']['eventful_mean']>low[False]['native_disposable']['eventful_mean']
