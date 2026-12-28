"""Local soft observed trust drift and actual native receipts."""
import torch
import pytest
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase36 import mistake_wave
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_soft_replay import SoftReplayPolicy,soft_proposal,apply_soft_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_soft_actual_rounded_and_primal():
    g=torch.Generator().manual_seed(7);W=torch.randn(32,8,generator=g)*.1
    old=torch.randn(12,32,generator=g);new=torch.randn(9,32,generator=g);target=torch.arange(12)%8
    for limit in (.025,.05,.1):
        p=SoftReplayPolicy(limit,radius=.5);out,r=soft_proposal(W,old,target,new,p)
        assert r["admitted"] and r["selected"]["new_maximum"]<=limit
        assert r["selected"]["certified_winner_changes"]==0 and r["selected"]["actual_norm"]<=.50001
        O=old.double();N=new.double();E=-torch.softmax(O@W.double(),dim=-1);E[torch.arange(len(O)),target]+=1.
        mu=r["selected"]["mu"]
        primal=torch.linalg.solve(O.T@O+mu*(N.T@N)+p.ridge*torch.eye(W.shape[0],dtype=torch.float64),O.T@E)
        scale=min(1.,p.radius/max(float(primal.norm()),1e-12))
        assert torch.allclose(out,(W.double()+primal*scale).float(),rtol=0.,atol=2e-6)
    with pytest.raises(ValueError):soft_proposal(W,old,target+8,new,SoftReplayPolicy())


def test_actual_native_old_and_new_soft_local_update():
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(c,old[:2],1,"cam_replay_soft_unit_old")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    row=capture_wave(c,make,idx,sha,source,plan);_same_exposure(pilot,row)
    bank=c.spiking_language_loop.cam_event_replay_bank;bank_sha=data_sha256(bank)
    state=c.export_runtime_state();anchor=data_sha256(state)
    make,idx=curriculum(c,old[2:],1,"cam_replay_soft_unit_new")
    pilot,plan=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(state,remove_missing_attributes=True)
    new=mistake_wave(c,make,idx,2,anchor,source,plan,MistakePolicy("observe"))
    _same_exposure(pilot,new)
    current=_identity(c);tick=int(c.chemistry.tick)
    r=apply_soft_replay(c,policy=SoftReplayPolicy(.05),new_gate=new["gate"],
        expected_bank_sha256=bank_sha,anchor_sha256=current,source_sha256=source,disposable=True)
    assert r["protected_exact"] and r["actual_projector_atomic_writes"]==1 and r["actual_native_learn_batch_updates"]==0
    assert r["physical_ticks"]==0 and tick==int(c.chemistry.tick)
    assert r["receipt"]["selected"]["new_maximum"]<=.05 and r["receipt"]["selected"]["certified_winner_changes"]==0
