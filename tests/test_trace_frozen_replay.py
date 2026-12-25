"""Synthetic captured-evidence fixtures, not independently captured traces."""
from dataclasses import replace
import pytest
import torch

from test_trace_first_trainer import tiny
from ziwago.cortex.trace_frozen_replay import (
    FrozenReplayBatch, FrozenReplayConfig, fit_frozen_replay, replay_capture_sha256,
)
from ziwago.cognition.language.trace_role_geometry import RoleTraceBatch, apply_native_role_gate
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trainer_handoff import data_sha256


def batch(prefix):
    x=torch.zeros(3,516);x[0,0]=1;x[1,2]=1
    bins=torch.zeros(3,4,256);bins[:2,:,3]=1
    trace=torch.zeros(3,8,256);trace[:2,:,3]=1
    role=RoleTraceBatch(bins,torch.tensor([True,True,False]),trace)
    return FrozenReplayBatch(tuple(f'{prefix}:{i}' for i in range(3)),(prefix,)*3,
        x,role,apply_native_role_gate(x,role),torch.tensor([[2,3],[4,5],[6,-1]]),
        torch.tensor([[False,True],[True,False],[False,False]]),
        torch.tensor([[False,True],[True,False],[False,False]]),torch.tensor([0,1,2]),
        torch.tensor([[1],[0],[0]]),torch.ones(3,1,dtype=torch.bool))


def fit(tiny,tmp_path,train,dev,config=FrozenReplayConfig(epochs=3,lr=.2,chunk=16),digest=None):
    p=tmp_path/'private.pt';a=save_trace_anchor(tiny,p)
    return fit_frozen_replay(tiny,train,dev,anchor_path=p,anchor_receipt=a,
        expected_capture_sha256=replay_capture_sha256(a['anchor'],train,dev) if digest is None else digest,
        config=config)


def test_f0_candidate_only_decoder_and_raw_metrics(tiny,tmp_path):
    train,dev=batch('train'),batch('dev')
    before_capture=data_sha256(train.pre_role)
    original,candidate,report=fit(tiny,tmp_path,train,dev)
    assert report['changed_slots']==['decoder_sll'] and report['status']=='NOT_ACCEPTED'
    assert report['attempted_positions']==9 and report['eventful_positions']==6
    assert report['actual_native_ticks']==0 and not report['release_permitted'] and report['x'] is None
    assert report['after']['positions']==3 and report['after']['eventful_positions']==2
    assert report['after']['mean_nll'] < report['before']['mean_nll']
    assert report['after']['mean_scaled_nll'] < report['before']['mean_scaled_nll']
    for slot, package in candidate['packages'].items():
        if slot!='decoder_sll':
            assert data_sha256(package['payload'])==data_sha256(original['weights'][slot])
    assert export_native_bundle(tiny)['export_sha256']==original['export_sha256']
    assert data_sha256(train.pre_role)==before_capture


@pytest.mark.parametrize('bad,reason', [
    ('digest','digest'),('leak','leakage'),('winner','event validity'),('ground','event validity'),
    ('silent','Silent dwell'),('chronology','ordering'),('parity','parity'),('budget','budget'),
    ('bins','missing nonzero'),('token','not registered'),
])
def test_bad_f0_inputs_fail_closed(tiny,tmp_path,bad,reason):
    t,d=batch('train'),batch('dev');cfg=FrozenReplayConfig();digest=None
    if bad=='digest':digest='0'*64
    elif bad=='leak':d=replace(d,family_ids=t.family_ids)
    elif bad=='winner':t=replace(t,winning=torch.zeros_like(t.winning))
    elif bad=='ground':t=replace(t,grounded=torch.zeros_like(t.grounded))
    elif bad=='silent':t.pre_role[2,0]=1
    elif bad=='chronology':t.tick_ids[0,1]=t.tick_ids[0,0]
    elif bad=='parity':t.captured_post_role[0,0]+=1
    elif bad=='budget':cfg=replace(cfg,max_train_positions=2)
    elif bad=='bins':t.role.mesh_bins[0].zero_()
    elif bad=='token':t.targets[0]=99
    before=export_native_bundle(tiny)['export_sha256']
    with pytest.raises(ValueError,match=reason):
        fit(tiny,tmp_path,t,d,cfg,digest=digest)
    assert export_native_bundle(tiny)['export_sha256']==before
