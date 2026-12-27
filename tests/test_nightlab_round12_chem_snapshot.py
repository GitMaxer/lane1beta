"""Actual tick chemistry snapshot completeness, exact value and ownership."""
import copy
import math
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256


def configured():
    c=tiny_core()
    c.enable_integrated_organism()
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    c.chemistry.reward(-1.)
    return c


def sha(c):
    return data_sha256(c.life.export_tick_snapshot(c))


@pytest.mark.parametrize("outer",["phase_elapsed_ms","last_inputs","last_reward",
                                  "ticks_awake","is_awake","reward_events"])
def test_incomplete_outer_chemistry_rejected_before_native_owner_restore(outer):
    c=configured()
    snap=c.life.export_tick_snapshot(c)
    del snap["roots"]["chemistry"]["attributes"][outer]
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    before=sha(c)
    with pytest.raises(ValueError,match="incomplete chemistry"):
        c.life.restore_tick_snapshot(c,snap)
    assert c.life.torn_tick_report is None
    assert sha(c)==before


@pytest.mark.parametrize("owner,field",[("s","da_phasic"),("s","ado"),
                                        ("cfg","alpha_da"),("physiology_cfg","phasic_reward_gain")])
def test_incomplete_nested_chemistry_cannot_fallback_to_default(owner,field):
    c=configured()
    snap=c.life.export_tick_snapshot(c)
    del snap["roots"]["chemistry"]["attributes"][owner]["attributes"][field]
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    before=sha(c)
    with pytest.raises(ValueError,match="incomplete chemistry"):
        c.life.restore_tick_snapshot(c,snap)
    assert c.life.torn_tick_report is None
    assert sha(c)==before


def test_nested_legacy_state_tag_is_not_same_version_exact_snapshot():
    c=configured()
    snap=c.life.export_tick_snapshot(c)
    snap["roots"]["chemistry"]["attributes"]["s"]["__object__"]="ziwago.chemistry.modulators:ChemState"
    before=sha(c)
    with pytest.raises(ValueError,match="wrong owner type"):
        c.life.restore_tick_snapshot(c,snap)
    assert sha(c)==before


def test_export_rejects_missing_native_chemistry_instead_of_emitting_incomplete_receipt():
    c=configured()
    del c.chemistry.last_inputs
    with pytest.raises(ValueError,match="incomplete chemistry"):
        c.life.export_tick_snapshot(c)


def test_native_exact_snapshot_restores_signed_zero_reward_and_phase_and_detached_owner():
    c=configured(); chem=c.chemistry
    chem.s.da_phasic=-0.0
    chem.zone_ado[0]=-0.0
    chem.request_sleep()
    chem.phase_elapsed_ms=chem.physiology_cfg.nrem_min_ms-.25
    snap=c.life.export_tick_snapshot(c)
    s=snap["roots"]["chemistry"]["attributes"]
    before=data_sha256(snap)
    assert math.copysign(1.,s["s"]["attributes"]["da_phasic"])==-1.
    assert s["zone_ado"].data_ptr()!=chem.zone_ado.data_ptr()
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    assert chem.phase=="rem"
    c.life.restore_tick_snapshot(c,snap)
    assert sha(c)==before
    assert chem.phase=="nrem" and chem.phase_elapsed_ms==chem.physiology_cfg.nrem_min_ms-.25
    assert math.copysign(1.,chem.s.da_phasic)==-1.
    assert torch.signbit(chem.zone_ado[0])
    assert chem.zone_ado.data_ptr()!=s["zone_ado"].data_ptr()
    s["zone_ado"][0]=.5
    assert torch.signbit(chem.zone_ado[0])
    assert sha(c)==before


def test_exact_snapshot_retains_malformed_but_present_scalar_for_forensic_recovery():
    c=configured(); c.chemistry.s.da_phasic=2.1
    snap=c.life.export_tick_snapshot(c)
    before=data_sha256(snap)
    c.chemistry.s.da_phasic=0.
    c.life.restore_tick_snapshot(c,snap)
    assert c.chemistry.s.da_phasic==2.1
    assert sha(c)==before


def test_shared_chemistry_dataclass_reference_remains_exact_and_not_duplicated():
    c=configured(); c.life.chemistry_cfg_alias=c.chemistry.cfg
    snap=c.life.export_tick_snapshot(c)
    assert "__object_ref__" in snap["roots"]["chemistry"]["attributes"]["cfg"]
    before=data_sha256(snap)
    c.chemistry.cfg.alpha_da=.1
    c.life.restore_tick_snapshot(c,snap)
    assert c.life.chemistry_cfg_alias is c.chemistry.cfg
    assert sha(c)==before


@pytest.mark.parametrize("dtype,load_dtype,missing",[(torch.float64,torch.float64,False),
                        (torch.float64,torch.float32,False),
                        (torch.float32,torch.float32,False),
                        (torch.float64,torch.float64,True)])
def test_mesh_chemical_packing_matches_individual_cast_bytes_and_owner_isolation(dtype,load_dtype,missing):
    from ziwago.cortex.moe_cortex import _pack_mesh_chemical_snapshot
    atp=torch.tensor([-0.,.1,1.],dtype=dtype)
    ado=torch.tensor([1e-40,-0.,.35],dtype=dtype)
    load=None if missing else torch.tensor([1e-46,1e20,-0.],dtype=load_dtype)
    expected=torch.stack((atp.float(),ado.float(),
                          torch.zeros_like(atp.float()) if load is None else load.float()),dim=1)
    actual=_pack_mesh_chemical_snapshot(atp,ado,load,torch.device("cpu"))
    assert actual.dtype==torch.float32
    assert torch.equal(actual.reshape(-1).view(torch.uint8),expected.reshape(-1).view(torch.uint8))
    assert torch.signbit(actual[0,0]) and torch.signbit(actual[1,1])
    before=[data_sha256(v) for v in (atp,ado,load)]
    actual.fill_(99.)
    assert before==[data_sha256(v) for v in (atp,ado,load)]


def test_native_frame_chemistry_receipt_does_not_alias_current_owned_pools():
    c=configured()
    out=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    owner=c.chemistry
    before=sha(c)
    frame=out.zone_event_frames[0].chemistry
    expected=torch.stack((owner.zone_atp.float(),owner.zone_ado.float(),
                          owner.zone_load.float()),dim=1)
    assert torch.equal(frame.zone_state,expected)
    frame.zone_state.fill_(99.)
    frame.global_state["da_phasic"]=99.
    assert sha(c)==before
