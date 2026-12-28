"""Actual physical NREM callback binds historical local readout receipts."""
import pytest
import torch

from ziwago.organism_core import ZiwagoOrganism
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
from tools.probes.cam_native_phase49 import capture
from ziwago.research.cam_sleep_event_bridge import bind_sleep_events,sleep_event_trial
from ziwago.research.cam_physical_swr import physical_swr_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def test_actual_native_nrem_readout_source_receipt():
    core,old,*_=_build_forks(151)
    wrapper=ZiwagoOrganism.__new__(ZiwagoOrganism);wrapper.core_organism=core;wrapper.evaluation_depth=0
    core.external_sleep_phase_fn=wrapper._on_sleep_phase
    source=runtime_source_sha256();initial=core.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(core,old,1,"cam_physical_sleep_unit")
    pilot,plan=_wave(core,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    core.load_runtime_state(initial,remove_missing_attributes=True)
    old_train=capture(core,make,idx,sha,source,plan);_same_exposure(pilot,old_train)
    bank_sha=old_train["capture"]["bank_sha256"]
    index=bind_sleep_events(core,chronology=old_train["chronology"],gate_rows=old_train["gate"]["rows"],bank_sha256=bank_sha,
        anchor_sha256=_identity(core),source_sha256=source,namespace="unit-sleep-event",disposable=True)
    assert sum(len(b.event_indices) for b in index.bindings)==old_train["capture"]["records"]
    with pytest.raises(ValueError):
        with sleep_event_trial(wrapper,index=index,mode="linked",anchor_sha256=_identity(core),source_sha256=source,disposable=True):pass
    ch=core.chemistry;ch.zone_ado.fill_(.7);ch.s.ach=.41;ch.process_s=.6;ch.s.ado=.6
    anchor=_identity(core);clock=int(ch.tick);loop=core.spiking_language_loop;W=loop.w_projector.clone();count=loop.total_updates
    with physical_swr_trial(wrapper,mode="chronological",anchor_sha256=anchor,source_sha256=source,disposable=True) as swr, sleep_event_trial(
        wrapper,index=index,mode="linked",anchor_sha256=anchor,source_sha256=source,budget=4,disposable=True) as rows:
        wrapper.sleep_cycle(max_ticks=64)
    assert int(ch.tick)==clock+64 and swr
    writes=[r for r in rows if r["write"]]
    assert 1<=len(writes)<=4 and loop.total_updates==count+len(writes) and not torch.equal(W,loop.w_projector)
    assert all(r["linked"] and r["physical_ticks"]==r["mesh_credit_event_ticks"]==0 for r in writes)
