"""Actual native event source capture and explicit zero-physical-tick readout replay."""
import pytest

from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
from ziwago.research.cam_projector_replay import ReplayPolicy,apply_projector_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_native_captured_event_readout_only_replay():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(c,old[:2],1,"cam_replay_unit")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    row=capture_wave(c,make,idx,sha,source,plan);_same_exposure(pilot,row)
    bank=c.spiking_language_loop.cam_event_replay_bank
    assert row["capture"]["records"]==len(bank) and len(bank)>=2
    bank_sha=data_sha256(bank);anchor=_identity(c);tick=int(c.chemistry.tick)
    with pytest.raises(ValueError):
        apply_projector_replay(c,policy=ReplayPolicy("error",budget=2),expected_bank_sha256="0"*64,
                               anchor_sha256=anchor,source_sha256=source,disposable=True)
    assert _identity(c)==anchor
    r=apply_projector_replay(c,policy=ReplayPolicy("error",budget=2),expected_bank_sha256=bank_sha,
                             anchor_sha256=anchor,source_sha256=source,disposable=True)
    assert r["actual_projector_updates"]==2 and r["physical_ticks"]==0 and r["protected_exact"]
    assert int(c.chemistry.tick)==tick and data_sha256(bank)==bank_sha
    assert all(x["mesh_credit_event_ticks"]==0 for x in r["rows"])
