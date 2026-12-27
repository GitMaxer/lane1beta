"""Offline empirical response-twin tests; no default runtime changes."""
import math

import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round13_native_strata import (
    H,axis_coeff,gate,redistribute,study,summary)


def test_native_mesh_axis_directions_preserve_exact_mass_and_support():
    mesh=CorticalSynapticMesh(3,128,seed=19)
    old=mesh.zone_connection_weights.clone()
    t=data_sha256(mesh.zone_targets)
    for i in range(4):
        for r in (H,-H,H/2,-H/2):
            mesh.zone_connection_weights.copy_(old)
            rec=redistribute(mesh,axis_coeff(i,r))
            assert rec['exact_row_sum'] and rec['positive_support']
            assert rec['targets_sha']==t and rec['norm']>0
            assert torch.equal(mesh.zone_connection_weights.sum(-1),old.sum(-1))
            assert torch.equal(mesh.zone_connection_weights.double().sum(-1),old.double().sum(-1))
    with pytest.raises(ValueError):redistribute(mesh,[1.,0.,0.,0.])


def dummy():
    return dict(frames=dict(ticks=[1],active=[[0,1]],spikes=torch.zeros(1,3,1,2),
                            final_sources=torch.full((1,1,2),-1)),raw_source=torch.full((1,1,2),-1),
                eventful=False)


def test_gate_is_baseline_only_and_rejects_unidentified_unstable_outside():
    train=dummy();base=dummy();fit={0:{'stable':True},1:{'stable':False}}
    assert gate(base,train,fit,[H/4,0.,0.,0.])=='predicted'
    assert gate(base,train,fit,[0.,H/4,0.,0.])=='unstable_calibration_axis'
    assert gate(base,train,fit,[0.,0.,H/4,0.])=='unidentified_direction'
    assert gate(base,train,fit,[H,0.,0.,0.])=='outside_local_l1_radius'
    base['frames']['active']=[[1,0]]
    assert gate(base,train,fit,[H/4,0.,0.,0.])=='unmatched_baseline_stratum'


def test_actual_native_heldout_prefix_and_direction_trial():
    r=study(19,quick=True)
    assert r['anchor_sha']==r['restored_sha']
    assert r['observer_parity'] and r['no_route_lock_supplied']
    assert len(r['calibration'])==3 and len(r['heldout_rows'])==12
    assert r['calibration_prefix']!=r['heldout_prefix']
    assert r['summary']['predicted']+r['summary']['abstained']==len(r['heldout_rows'])
    for row in r['heldout_rows']:
        assert row['restored_sha']==r['anchor_sha']
        assert row['intervention']['exact_row_sum'] and row['intervention']['positive_support']
        assert row['actual_tick_ids']==[v['tick'] for v in row['actual_voltage']]
        assert row['actual_active_zones']==[v['active'] for v in row['actual_voltage']]
        for metric in row['metrics'].values():
            assert math.isfinite(metric['error_l2'])
    assert any(not row['retrospectively_same_stratum'] for row in r['heldout_rows'])
    assert all(v['restored_sha']==r['anchor_sha'] for v in r['ff_stress'])
    assert not r['release_permitted'] and not r['language_quality_claimed']
