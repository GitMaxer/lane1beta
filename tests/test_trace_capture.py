"""Observational capture tests use actual native cortical_features (synthetic frames)."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.trace_capture import (
    capture_native_observations, observations_to_frozen_replay,
)
from ziwago.cortex.trace_frozen_replay import _prepare
from ziwago.cognition.language.trace_role_geometry import apply_native_role_gate


def _loop():
    loop = CoincidenceLanguageLoop(SimpleNamespace(n_in=64,n_columns=2,neurons_per_column=128))
    loop.learning_enabled=False
    return loop


def _out(event=True, ticks=(7,8)):
    frames=[]
    for i,tick in enumerate(ticks):
        sources=torch.full((1,128),-2,dtype=torch.long)
        spikes=torch.zeros(2,1,128)
        if event and i==0:
            sources[0,0]=1
            spikes[1,0,9]=1.
        frames.append(SimpleNamespace(tick_id=tick,mesh_final_source=sources,
            spikes_by_zone=spikes,mesh_activity=torch.ones(1,128),
            zone_afferents=torch.rand(2,1,64)))
    return SimpleNamespace(language_onset=True,zone_event_frames=tuple(frames))


def test_real_native_capture_is_paired_detached_role_and_silent():
    loop=_loop()
    role=torch.rand(8,256)
    loop._active_role_aligned_trace=role
    f0=loop.cortical_features
    with capture_native_observations(loop) as cap:
        with pytest.raises(RuntimeError): _=cap.observations
        output=loop.cortical_features(_out())
        loop._active_role_aligned_trace=None
        silence=loop.cortical_features(_out(False,(9,)))
    assert loop.cortical_features==f0 and '_event_code' not in vars(loop)
    a,b=cap.observations
    assert a.tick_ids==(7,8) and a.winning==(True,False) and a.grounded==(True,False)
    assert a.eventful and not b.eventful
    assert torch.equal(a.post_role, output)
    assert not torch.equal(a.pre_role, a.post_role)
    assert torch.count_nonzero(silence)==0
    assert torch.count_nonzero(b.mesh_bins)==0 and torch.count_nonzero(b.pre_role)==0
    assert a.role_trace is not None and b.role_trace is None
    assert not a.pre_role.requires_grad
    prev=a.post_role.clone(); rc=a.role_trace.clone()
    output.zero_();role.zero_();loop.last_mesh_vector_bins.add_(100)
    assert torch.equal(prev,a.post_role) and torch.equal(rc,a.role_trace)
    target=torch.tensor([2,4]); loop.token_to_col={2:0,4:1}
    batch=observations_to_frozen_replay(cap.observations,case_ids=('a','b'),family_ids=('x','x'),targets=target)
    assert torch.equal(batch.tick_ids,torch.tensor([[7,8],[9,-1]]))
    assert batch.role.role_present.tolist()==[True,False]
    torch.testing.assert_close(batch.captured_post_role,apply_native_role_gate(batch.pre_role,batch.role))
    read,y,events,_,_=_prepare(batch,loop,'cpu')
    assert y.tolist()==[0,1] and events.tolist()==[True,False]
    assert torch.equal(read,batch.captured_post_role)
    target.zero_(); a.pre_role.zero_()
    assert batch.targets.tolist()==[2,4] and batch.pre_role[0].count_nonzero()


@pytest.mark.parametrize('bad',['wrong_mode','other_arch','learning','no_frames','ungrounded','missing_source','invalid_tick','nested','direct_event','empty'])
def test_fails_closed_and_restores(bad):
    loop=_loop(); out=_out()
    if bad=='other_arch': loop.architecture_id=loop.UNIT_POPULATION
    if bad=='learning': loop.learning_enabled=True
    if bad=='no_frames': out.zone_event_frames=()
    if bad=='ungrounded': out.zone_event_frames[0].spikes_by_zone.zero_()
    if bad=='missing_source': out.zone_event_frames[0].mesh_final_source=None
    if bad=='invalid_tick': out.zone_event_frames[1].tick_id=7
    f0,c0=loop.cortical_features,loop._event_code
    with pytest.raises((ValueError,RuntimeError)):
        with capture_native_observations(loop):
            if bad=='nested':
                with capture_native_observations(loop): pass
            elif bad=='direct_event':
                loop._event_code(None,None,None)
            elif bad!='empty':
                loop.cortical_features(out,mode='shuffled' if bad=='wrong_mode' else None)
    assert loop.cortical_features==f0 and loop._event_code==c0


def test_caught_failure_poisoned_context_and_old_instance_override_restored(monkeypatch):
    loop=_loop(); original=loop._event_code
    override=lambda *a,**k: original(*a,**k)
    monkeypatch.setattr(loop,'_event_code',override)
    with pytest.raises(RuntimeError,match='Incomplete'):
        with capture_native_observations(loop) as cap:
            loop.cortical_features(_out())
            with pytest.raises(ValueError): loop.cortical_features(_out(),mode='disabled')
    assert loop._event_code is override
    with pytest.raises(RuntimeError): _=cap.observations
