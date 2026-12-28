"""Actual applied write magnitude selection, matched native owner."""
import pytest
from tools.probes.cam_native_phase44 import capture_wave,normalized_state_sha
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
from ziwago.research.cam_projector_replay import EventRetentionPolicy
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_native_top_applied_delta_retention_is_bounded_exact():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(c,old[:2],1,"cam_priority_unit")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    full=capture_wave(c,make,idx,sha,source,plan,EventRetentionPolicy())
    _same_exposure(pilot,full)
    normal=normalized_state_sha(c.export_runtime_state())
    rows=full["gate"]["rows"];assert len(rows)>4
    c.load_runtime_state(initial,remove_missing_attributes=True);assert _identity(c)==sha
    narrow=capture_wave(c,make,idx,sha,source,plan,EventRetentionPolicy("delta",4))
    _same_exposure(pilot,narrow);assert narrow["gate"]["rows"]==rows
    got=c.spiking_language_loop.cam_event_replay_bank
    winners=sorted(rows,key=lambda y:(y["actual_applied_norm"],-y["native_tick"]),reverse=True)[:4]
    expected=sorted((r["pair_index"],r["position"]) for r in winners)
    assert sorted(tuple(v["retention_slot"]) for v in got)==expected
    assert len(got)==narrow["capture"]["records"]==4 and narrow["capture"]["actual_observed_events"]==len(rows)
    other=normalized_state_sha(c.export_runtime_state())
    assert normal==other
    with pytest.raises(ValueError):EventRetentionPolicy("all",4)
