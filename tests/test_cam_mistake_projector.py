"""Actual local mistake history and native event-bound projector gate."""
import pytest
import torch

from ziwago.research.cam_mistake_projector import MistakePolicy,gate_decision,context_keys
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from tools.probes.cam_native_phase36 import mistake_wave
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES


def test_memorized_mistake_and_conflict_decisions():
    p=MistakePolicy("memorized",confidence_margin=.20)
    easy=torch.tensor([.1,.8,.2])
    r=gate_decision(easy,1,0.,False,p);assert not r["immediate_update"] and not r["memorized_update"]
    r=gate_decision(easy,1,.6,False,p);assert not r["immediate_update"] and r["memorized_update"]
    assert gate_decision(easy,2,0.,False,p)["wrong"]
    assert gate_decision(easy,1,0.,True,p)["immediate_update"]
    assert gate_decision(torch.tensor([.9,.95,0.]),1,0.,False,p)["uncertain"]
    pairs=[TokenizedDialogPair("x",[1,2],[3],1.,split="train"),TokenizedDialogPair("x",[1,2],[4],1.,split="train")]
    keys,contested=context_keys(pairs,{(0,0):((),3,"continue",False),(1,0):((),4,"continue",False)})
    assert keys[(0,0)]==keys[(1,0)] and keys[(0,0)] in contested


def test_actual_native_mistake_scope_preserves_physical_receipts():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();state=c.export_runtime_state();sha=data_sha256(state)
    make,idx=curriculum(c,old[:2],1,"cam_mistake_unit_old")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(state,remove_missing_attributes=True)
    pre=mistake_wave(c,make,idx,1,sha,source,plan,MistakePolicy("observe"))
    _same_exposure(pilot,pre)
    assert pre["gate"]["rows"] and pre["gate"]["skipped"]==0
    anchor_state=c.export_runtime_state();anchor=data_sha256(anchor_state)
    pilot,plan=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(anchor_state,remove_missing_attributes=True)
    assert _identity(c)==anchor
    result=mistake_wave(c,make,idx,2,anchor,source,plan,MistakePolicy("memorized"))
    _same_exposure(pilot,result)
    g=result["gate"]
    assert g["start_count"]==pre["gate"]["end_count"] and g["rows"]
    assert g["end_count"]-g["start_count"]==len(g["rows"])
    assert all(r["actual_projector_write"]==r["memorized_update"] for r in g["rows"])
    assert all(r["actual_applied_norm"]==0 for r in g["rows"] if not r["actual_projector_write"])
