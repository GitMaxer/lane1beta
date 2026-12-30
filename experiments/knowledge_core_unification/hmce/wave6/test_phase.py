"""Wave 6 bounded physical intervention and observed-prefix contracts."""
from types import SimpleNamespace
from pathlib import Path
import sys
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
from ziwago.core.phase_recovery import (CompositionalFrame,prefix_cue,EventQualifiedRecovery,current_recovery,PhysiologyBinding)
from ziwago.core.sequence_attractor import SequenceFrame,current_frame
from ziwago.core.dendritic_binding import BranchProfile
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def profile():return BranchProfile('1'*64,'2'*64,(.5,.4,.7,-.3,1.,.1,.7),(True,)*7)
def frame_owner():return SimpleNamespace(d_features=516)
def vec(n):return torch.randn(64,generator=torch.Generator().manual_seed(n))

def test_exact_observed_prefix_coordinate_adjoint_and_shared_axes():
    owner=frame_owner();p=profile();a,b=vec(10),vec(20)
    f=CompositionalFrame(owner,p,2,True,prefix_cue([a,b]));g=CompositionalFrame(owner,p,2,True,prefix_cue([b,a]))
    assert f.pin!=g.pin and f.cue!=g.cue
    x=torch.randn(516);y=torch.randn(516);d=f.transform(x);base=SequenceFrame(owner,p,2,True).transform(x)
    torch.testing.assert_close(d.norm(),x.norm());torch.testing.assert_close(f.transform(d),x,rtol=0,atol=0)
    torch.testing.assert_close(d@y,x@f.transform(y));idx=torch.arange(516)%4!=3
    torch.testing.assert_close(d[idx],base[idx],rtol=0,atol=0)
    assert not torch.equal(d,g.transform(x));assert f.transform(torch.zeros(516)).count_nonzero()==0

def test_prefix_cue_onset_unknown_and_invalid():
    o=frame_owner();p=profile();x=torch.rand(516)
    assert prefix_cue([])==() and prefix_cue([torch.zeros(64)])==()
    f=CompositionalFrame(o,p,0,True,());g=SequenceFrame(o,p,0,True)
    assert torch.equal(f.transform(x),g.transform(x))
    with pytest.raises(ValueError):CompositionalFrame(o,p,0,True,prefix_cue([vec(1)]))
    with pytest.raises(ValueError):prefix_cue([torch.zeros(63)])
    with pytest.raises(ValueError):prefix_cue([torch.full((64,),float('nan'))])
    f=CompositionalFrame(o,p,1,False,prefix_cue([vec(1)]));assert f.transform(x) is x

def test_frame_scope_and_native_ticket_wrong_observed_prefix():
    from test_wave36_prediction_provenance import fixture
    from ziwago.cortex.spiking_language import _PREDICTIONS
    from ziwago.organism.trainer_handoff import data_sha256
    _,out,loop=fixture(compact=True);p=profile()
    f=CompositionalFrame(loop,p,1,True,prefix_cue([vec(1)]));other=CompositionalFrame(loop,p,1,True,prefix_cue([vec(2)]))
    with f.activate():
        assert current_frame(loop) is f and current_frame(frame_owner()) is None
        loop.predict(out,loop.token_ids)
    before=data_sha256(loop.w_projector)
    with other.activate():
        with pytest.raises(ValueError,match='Changed weights, event'):loop.learn(out,102,loop.token_ids)
    assert data_sha256(loop.w_projector)==before and loop in _PREDICTIONS
    with f.activate():assert loop.learn(out,102,loop.token_ids)['updated']
    assert loop not in _PREDICTIONS

def owner():
    pool=SimpleNamespace(theta=torch.tensor([-48.,-55.,-62.]),theta_base=torch.tensor([-58.,-58.,-58.]),v=torch.tensor([-71.,-69.,-70.]))
    return SimpleNamespace(chemistry=SimpleNamespace(phase='awake'),moe_cortex=SimpleNamespace(columns=[SimpleNamespace(pyr=pool)])),pool

def frames(atp=.95):return (SimpleNamespace(chemistry=SimpleNamespace(zone_state=torch.tensor([[atp,.1,.05]]))),)

def test_adaptive_partial_positive_release_only_after_silence():
    o,p=owner();theta=p.theta.clone();base=p.theta_base.clone();v=p.v.clone();r=EventQualifiedRecovery(o,mode='adaptive',cap=1)
    assert r.decide(0,frames(),False,True)
    torch.testing.assert_close(p.theta,torch.tensor([-53.,-56.5,-62.]))
    assert torch.equal(p.theta_base,base) and torch.equal(p.v,v)
    assert r.audit[-1]['release']['max_removed_mv']==5.
    after=p.theta.clone();assert not r.decide(1,frames(),False,True);assert torch.equal(p.theta,after)

@pytest.mark.parametrize('bad',('event','unobserved','low_atp','missing_atp','sleep','revoked'))
def test_adaptive_fail_closed(bad):
    o,p=owner();before=p.theta.clone();o.chemistry.phase='sleep' if bad=='sleep' else 'awake'
    r=EventQualifiedRecovery(o,mode='adaptive',grant=bad!='revoked')
    fs=() if bad=='missing_atp' else frames(.3 if bad=='low_atp' else .95)
    assert not r.decide(0,fs,bad=='event',bad!='unobserved')
    assert torch.equal(p.theta,before)

def test_yoked_control_can_continue_eventful_without_threshold_edit():
    o,p=owner();before=p.theta.clone();r=EventQualifiedRecovery(o,mode='yoked',cap=1)
    assert r.decide(0,frames(),True,True) and torch.equal(p.theta,before)
    assert not r.decide(1,frames(),True,True)
    with r.activate():
        assert current_recovery(o) is r and current_recovery(object()) is None
        try:
            with EventQualifiedRecovery(o,mode='adaptive',grant=False).activate():
                assert current_recovery(o) is None;raise RuntimeError('scope')
        except RuntimeError:pass
        assert current_recovery(o) is r
    assert current_recovery(o) is None

@pytest.mark.parametrize('mode',('adaptive','yoked'))
def test_native_window_preserves_one_onset_and_actual_frames(mode):
    org=object.__new__(Flat);o,p=owner();org.chemistry=o.chemistry;org.moe_cortex=o.moe_cortex;calls=[]
    def present(core,x,**opts):
        calls.append(opts);tick=len(calls);f=frames()[0];f.tick_id=tick;f.mesh_activity=x
        return SimpleNamespace(zone_event_frames=(f,),spike_count_window=torch.tensor([tick],dtype=torch.float32))
    org.life=SimpleNamespace(present=present,cfg=SimpleNamespace(language_full_window=True,ticks_per_token=1))
    org.spiking_language_loop=SimpleNamespace(_final_zonal_source_mask=lambda f:torch.tensor([f.tick_id==2 or mode=='yoked']))
    r=EventQualifiedRecovery(org,mode=mode,cap=1)
    with r.activate():out=org._present_language_window(torch.ones(1),concepts=None,cortical_learning=True,hippocampal_learning=False,dwell_value_signal=0.,min_dwell=1,extra_windows=1)
    assert [c['token_event_at_start'] for c in calls]==[True,False]
    assert [f.tick_id for f in out.zone_event_frames]==[1,2]
    assert out.dwell_telemetry['recovery_extra_windows_used']==1
    assert len(r.audit)==2 and r.audit[0]['continued'] and not r.audit[1]['continued']

def test_physiology_factor_records_actual_ignition_and_bounded_soma():
    t=SimpleNamespace(k=7);b=PhysiologyBinding((t,),profile(),mode='typed',grant=True,soma_mode='linear_clamp')
    v=torch.tensor([-70.,-20.]);th=torch.tensor([-30.,-30.]);b.ignition(t,v,th,v>th)
    assert b.ignition_audit[0]['positive_count']==1 and b.ignition_audit[0]['margin_max']==10.
    d=torch.tensor([3.,10.]);native=torch.tensor([4.,7.]);assert torch.equal(b.somatic(t,d,native),torch.tensor([3.,8.]));assert b.somatic_audit[0]['actual_saturated']==1
    assert b.somatic(object(),d,native) is native
