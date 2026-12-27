"""Wave39: physical owner substep rollback, legal low precision clocks, admission."""
import math
import pytest
import torch

from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig
from ziwago.chemistry.volume import VolumeTransmission


def test_later_positive_phase_gap_must_not_ghost_transition_or_commit():
    p=OrganismPhysiology(1,PhysiologyConfig(nrem_min_ms=.5,
        rem_duration_ms=1e-10,integration_step_ms=.5))
    p.time_ms=1e15
    p.request_sleep()
    before=p.telemetry()
    old_atp,old_ado,old_load,old_s,old_events=(p.zone_atp,p.zone_ado,p.zone_load,p.s,p.phase_events)
    with pytest.raises(ValueError,match="later substep cannot advance"):
        p.advance(torch.zeros(1),dt_ms=1.)
    assert p.telemetry()==before
    assert (p.zone_atp is old_atp and p.zone_ado is old_ado and p.zone_load is old_load
            and p.s is old_s and p.phase_events is old_events)


def test_positive_dwell_increment_must_advance_even_when_absolute_clock_can():
    p=OrganismPhysiology(1)
    p.phase_elapsed_ms=1e15
    with pytest.raises(ValueError,match="physiology clock"):
        p.advance(torch.zeros(1),dt_ms=.001)
    assert p.tick==0 and p.time_ms==0 and p.phase_elapsed_ms==1e15


def test_decimal_substeps_do_not_invent_phantom_final_interval(monkeypatch):
    p=OrganismPhysiology(1,PhysiologyConfig(integration_step_ms=.1))
    steps=[]
    original=p._integrate
    def record(*args):
        steps.append(args[-1])
        return original(*args)
    monkeypatch.setattr(p,"_integrate",record)
    p.advance(torch.zeros(1),dt_ms=1.)
    assert len(steps)==10
    assert math.fsum(steps)==1.
    assert p.tick==1 and p.time_ms==1.


def test_reward_rejects_bad_mutable_config_before_consuming_receipt():
    p=OrganismPhysiology(1)
    p.cfg.ne_tau=0.
    with pytest.raises(ValueError,match="ne_tau"):
        p.reward(1.)
    assert p.reward_events==0 and p.last_reward is None and p.s.da_phasic==0.


def test_sleep_request_rejects_invalid_current_owner_before_transition():
    p=OrganismPhysiology(1)
    p.s.ach=float("nan")
    with pytest.raises(ValueError,match="ach"):
        p.request_sleep()
    assert p.phase=="awake" and p.is_awake and not p.phase_events


def test_sleep_request_bad_mutable_config_cannot_append_transition():
    p=OrganismPhysiology(1)
    p.physiology_cfg.ach_nrem_tau_ms=0.
    with pytest.raises(ValueError,match="ach_nrem_tau_ms"):
        p.request_sleep()
    assert p.phase=="awake" and p.is_awake and not p.phase_events


@pytest.mark.parametrize("dtype,elapsed",[(torch.bfloat16,300),(torch.float16,2100)])
def test_low_precision_concentrations_keep_real_elapsed_clock(dtype,elapsed):
    v=VolumeTransmission(1,radius=0)
    ca=torch.zeros(1,dtype=dtype)
    spikes=torch.ones_like(ca)
    for _ in range(elapsed):v.step(ca,spikes)
    assert float(v.attract_dur[0])==elapsed
    assert v.attract_dur.dtype==torch.float32
    assert v.no.dtype==dtype and v.h2s.dtype==dtype and v.ecb_field.dtype==dtype


@pytest.mark.parametrize("packed",[False,True])
def test_unrepresentable_fp32_fatigue_counter_rejects_all_fields_atomically(packed,monkeypatch):
    v=VolumeTransmission(1,radius=0)
    v.attract_dur.fill_(2.**24)
    monkeypatch.setattr(v,"_use_packed_checks",lambda _:packed)
    names=("no","h2s","ecb_field","attract_dur","last_eject")
    before={n:getattr(v,n) for n in names}
    values={n:t.clone() for n,t in before.items()}
    with pytest.raises(ValueError,match="fatigue duration"):
        v.step(torch.ones(2,1),torch.ones(2,1))
    for name in names:
        assert getattr(v,name) is before[name]
        torch.testing.assert_close(getattr(v,name),values[name],rtol=0,atol=0)


def test_dtype_change_preserves_wider_elapsed_counter():
    v=VolumeTransmission(1,radius=0)
    v.step(torch.zeros(1,dtype=torch.float64),torch.ones(1,dtype=torch.float64),dt_ms=2**24)
    assert v.attract_dur.dtype==torch.float64
    v.step(torch.zeros(1,dtype=torch.float32),torch.ones(1,dtype=torch.float32),dt_ms=1.)
    assert v.attract_dur.dtype==torch.float64
    assert float(v.attract_dur[0])==2**24+1
