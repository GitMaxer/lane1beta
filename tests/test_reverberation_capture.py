from types import SimpleNamespace
import pytest
import torch
from ziwago.cortex.moe_cortex import ZoneEventFrame, MeshChemicalSnapshot
from ziwago.core.reverberation_capture import ZoneReverberationCapture

def owner():return SimpleNamespace(chemistry=SimpleNamespace(tick=0,time_ms=0.,phase='awake'))
def frame(core,t,active=(0,),values=None,tm=None,phase='awake'):
    ch=core.chemistry;ch.tick=t;ch.time_ms=float(t if tm is None else tm);ch.phase=phase
    s=torch.zeros(2,1,3) if values is None else values
    ss=MeshChemicalSnapshot(t,phase,{},torch.zeros(2,3))
    f=ZoneEventFrame(t,active,torch.ones(2),s,chemistry=ss)
    return SimpleNamespace(zone_event_frames=(f,))

def test_active_zero_not_inactive_and_snapshot():
    core=owner();cap=ZoneReverberationCapture(n_zones=2,trajectory_id='arm-A')
    out=frame(core,1);s=cap.record_native_step(core,out)
    assert s.counts==(0,None)
    out.zone_event_frames[0].spikes_by_zone[0].fill_(1)
    assert cap.samples[0].counts==(0,None)
    cap.record_native_step(core,frame(core,2,active=(1,)))
    assert cap.diagnose(0)['reason']=='incomplete_exposure'
    assert cap.diagnose(1)['reason']=='incomplete_exposure'

def test_gaps_phase_mismatch_and_duplicate():
    core=owner();cap=ZoneReverberationCapture(n_zones=2,trajectory_id='arm-A')
    cap.record_native_step(core,frame(core,1));out=frame(core,2,tm=3.)
    cap.record_native_step(core,out)
    assert cap.diagnose(0)['reason']=='nonuniform_or_missing_physical_tick'
    with pytest.raises(ValueError):cap.record_native_step(core,out)
    assert len(cap.samples)==2
    cap=ZoneReverberationCapture(n_zones=2,trajectory_id='arm-B')
    cap.record_native_step(core,frame(core,3));cap.record_native_step(core,frame(core,4,phase='nrem'))
    assert cap.diagnose(0)['reason']=='mixed_physiology_phase'

def test_wrong_timestamp_owner_batch_and_inactive_events_are_atomic():
    core=owner();cap=ZoneReverberationCapture(n_zones=2,trajectory_id='arm-A')
    out=frame(core,1);core.chemistry.tick=2
    with pytest.raises(ValueError):cap.record_native_step(core,out)
    with pytest.raises(ValueError):cap.record_native_step(core,frame(core,2,values=torch.zeros(2,2,3)))
    bad=torch.zeros(2,1,3);bad[1,0,0]=1
    with pytest.raises(ValueError):cap.record_native_step(core,frame(core,2,values=bad))
    assert not cap.samples
    cap.record_native_step(core,frame(core,3))
    other=owner()
    with pytest.raises(ValueError):cap.record_native_step(other,frame(other,4))
    assert len(cap.samples)==1

def test_full_exposure_silence():
    core=owner();cap=ZoneReverberationCapture(n_zones=2,trajectory_id='arm-A')
    for t in range(1,257):cap.record_native_step(core,frame(core,t,active=(0,1)))
    r=cap.diagnose(0);assert r['reason']=='silent_or_constant' and r['exposed_samples']==256

def test_actual_native_integrated_tick_capture_is_read_only():
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.trainer_handoff import data_sha256
    core=tiny_core()
    cap=ZoneReverberationCapture(n_zones=core.moe_cortex.n_columns,trajectory_id='tiny-actual-native-tick')
    for i in range(6):
        out=core.life.tick(core,torch.ones(64))
        before=data_sha256(core.export_runtime_state())
        sample=cap.record_native_step(core,out)
        after=data_sha256(core.export_runtime_state())
        assert before==after
        f=out.zone_event_frames[0]
        assert sample.tick==core.chemistry.tick
        assert sample.counts==tuple(int(f.spikes_by_zone[z].sum()) if z in f.active_zone_ids else None for z in range(cap.n_zones))
    assert len(cap.samples)==6
