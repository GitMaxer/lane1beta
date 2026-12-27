"""Authoritative live chemistry/phase admission; detached gate receipts."""
import pytest
import torch

from test_v19_spiking_language import tiny_core,TokenizedDialogPair
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def configured(enabled=True):
    c=tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(
        ticks_per_token=4,dual_hippocampus_enabled=False))
    c.chemistry_actuation_enabled=enabled
    return c


def sha(c):
    return data_sha256(c.export_runtime_state())


BAD=[("da",-0.1),("da_phasic",2.1),("is_awake",1),
     ("ach",2.1),("phase","invalid"),("time_ms",-1.)]


def corrupt(c,kind,value):
    owner=c.chemistry if kind in ("is_awake","phase","time_ms") else c.chemistry.s
    setattr(owner,kind,value)


@pytest.mark.parametrize("kind,value",BAD)
def test_authoritative_bundle_rejects_nonphysical_scalar_before_read(kind,value):
    c=configured()
    corrupt(c,kind,value)
    before=sha(c)
    for reader in (c.chemistry.bundle,
                   lambda:c.chemistry.advance(torch.zeros(2),dt_ms=0.),
                   c._language_learning_gain):
        with pytest.raises(ValueError,match="chemical bundle"):
            reader()
        assert sha(c)==before


@pytest.mark.parametrize("kind,value",BAD[:3])
@pytest.mark.parametrize("enabled",[True,False])
def test_real_training_wave_rejects_nonphysical_transmitter_phase_before_vocabulary(kind,value,enabled):
    c=configured(enabled)
    corrupt(c,kind,value)
    assert c.dendritic_plateau_readout.col_to_tok==[]
    before=sha(c)
    pair=TokenizedDialogPair("native_chemistry_fixture",[1],[3,4],1.)
    with pytest.raises(ValueError):
        c.train_wave_with_neuromodulator_reward([pair],training_modules={"dendritic"})
    assert c.chemistry.tick==0
    assert c.dendritic_plateau_readout.col_to_tok==[]
    assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_dwell_uses_live_phys_scalar_admission_even_when_actuators_off(enabled):
    c=configured(enabled)
    c.chemistry.s.da_phasic=2.1
    before=sha(c)
    with pytest.raises(ValueError,match="dwell.*da_phasic"):
        c.life.allocate_dwell_budget(c,.5)
    assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_supplied_previous_bundle_cannot_admit_corrupt_current_phase(enabled):
    c=configured(enabled)
    bundle=c.chemistry.bundle()
    c.chemistry.is_awake=1
    before=sha(c)
    with pytest.raises(ValueError,match="phase/awake"):
        c.life.modulator_bundle(c,bundle)
    assert sha(c)==before


def test_native_gate_and_load_receipts_are_detached_from_live_owners():
    c=configured()
    c.life.training_active=True
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    before=sha(c)
    report=c.life.telemetry(c)
    expected=list(c.life.last_tick["zone_learning_enabled"])
    applied=list(c.chemistry.last_inputs["effective_load"])
    report["last_tick"]["zone_learning_enabled"][0]=not expected[0]
    report["last_tick"]["plasticity_gate_temporal_contract"]["applied"]="fabricated"
    report["physiology"]["last_inputs"]["effective_load"][0]=123.
    assert c.life.last_tick["zone_learning_enabled"]==expected
    assert c.life.last_tick["plasticity_gate_temporal_contract"]["applied"]=="admitted_current_cortical_tick"
    assert c.chemistry.last_inputs["effective_load"]==applied
    assert sha(c)==before


def test_native_nrem_phase_receipt_is_not_mutable_alias():
    c=configured()
    c.chemistry.request_sleep()
    # Actual physiological transition after request: NREM -> REM at boundary.
    c.chemistry.phase_elapsed_ms=c.chemistry.physiology_cfg.nrem_min_ms-.25
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    before=sha(c)
    assert c.chemistry.phase=="rem" and c.life.phase_events
    report=c.life.telemetry(c)
    assert report["phase_events"][-1]["to"]=="rem"
    report["phase_events"][-1]["to"]="fabricated"
    assert c.life.phase_events[-1]["to"]=="rem"
    assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_valid_signed_raw_reward_and_native_clock_are_retained(enabled):
    c=configured(enabled)
    c.chemistry.reward(-1.)
    assert c.chemistry.s.da_phasic<0.
    c.life.training_active=True
    out=c.life.tick(c,torch.ones(64)*.2,route_lock_ids=[0,1])
    exact_da=c.life.last_tick["da_phasic"]
    assert c.chemistry.tick==1
    assert exact_da==out.zone_event_frames[0].chemistry.global_state["da_phasic"]
    if not enabled:
        assert exact_da==0. and c.chemistry.s.da_phasic<0.


@pytest.mark.parametrize("enabled",[True,False])
@pytest.mark.parametrize("change",["sleep","reward"])
def test_same_tick_stale_raw_bundle_rejected_after_actual_phase_or_reward_change(enabled,change):
    c=configured(enabled)
    old=c.chemistry.bundle()
    if change=="sleep":
        c.chemistry.request_sleep()
    else:
        c.chemistry.reward(-1.)
    assert c.chemistry.tick==old["tick"]==0
    before=sha(c)
    with pytest.raises(ValueError,match="stale or inconsistent"):
        c.life.modulator_bundle(c,old)
    assert sha(c)==before
    assert c.life.modulator_bundle(c,c.chemistry.bundle())==c.life.modulator_bundle(c)


@pytest.mark.parametrize("kind",["fake_da","bool_tick","signed_zero"])
def test_explicit_raw_bundle_cannot_fabricate_chemistry_receipt_values(kind):
    c=configured()
    c.chemistry.s.da_phasic=-0.0
    raw=c.chemistry.bundle()
    if kind=="fake_da": raw["da"]+=.1
    elif kind=="bool_tick": raw["tick"]=False
    else: raw["da_phasic"]=0.
    before=sha(c)
    with pytest.raises(ValueError,match="stale or inconsistent"):
        c.life.modulator_bundle(c,raw)
    assert sha(c)==before
