"""Local projected CE-residual correction and actual native observed feature scope."""
import torch
import pytest
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase36 import mistake_wave
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_protected_replay import ProtectedReplayPolicy,proposal,apply_protected_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_protected_dual_gram_actual_rounded_logits():
    g=torch.Generator().manual_seed(7);W=torch.randn(32,8,generator=g)*.1
    old=torch.randn(12,32,generator=g);new=torch.randn(9,32,generator=g);target=torch.arange(12)%8
    for mode in ("raw","protected","sham"):
        out,r=proposal(W,old,target,new,ProtectedReplayPolicy(mode,radius=.5))
        assert not torch.equal(W,out)
        assert r["actual_norm"]<=.50001 and r["rank"]==9
        if mode=="protected":assert torch.allclose(new@W,new@out,atol=1e-5,rtol=0.)
    with pytest.raises(ValueError):proposal(W,old,target+8,new,ProtectedReplayPolicy())


def test_actual_native_old_and_new_local_protected_update():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(c,old[:2],1,"cam_replay_protected_unit_old")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    row=capture_wave(c,make,idx,sha,source,plan);_same_exposure(pilot,row)
    bank=c.spiking_language_loop.cam_event_replay_bank;bank_sha=data_sha256(bank)
    state=c.export_runtime_state();anchor=data_sha256(state)
    make,idx=curriculum(c,old[2:],1,"cam_replay_protected_unit_new")
    pilot,plan=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(state,remove_missing_attributes=True)
    new=mistake_wave(c,make,idx,2,anchor,source,plan,MistakePolicy("observe"))
    _same_exposure(pilot,new)
    current=_identity(c);tick=int(c.chemistry.tick)
    r=apply_protected_replay(c,policy=ProtectedReplayPolicy(),new_gate=new["gate"],
        expected_bank_sha256=bank_sha,anchor_sha256=current,source_sha256=source,disposable=True)
    assert r["protected_exact"] and r["actual_projector_atomic_writes"]==1 and r["actual_native_learn_batch_updates"]==0
    assert r["physical_ticks"]==0 and tick==int(c.chemistry.tick)
    assert r["receipt"]["protected_new_max_logit_drift"]<=1e-5
