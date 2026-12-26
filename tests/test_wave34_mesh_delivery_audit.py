from types import SimpleNamespace
import pytest
import torch
from tools.probes.mesh_delivery_audit import audit_mesh_delivery
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.organism.trainer_handoff import data_sha256
from test_v19_spiking_language import tiny_core


def audit(frames, mesh):
    return audit_mesh_delivery(frames,mesh.zone_targets,mesh.zone_connection_weights,frozen_map_declared=True)


def physical_frame(mesh,tick,spikes,active):
    result=mesh.integrate(spikes,torch.tensor([1. if i in active else 0. for i in range(len(spikes))]),chemistry=None,tick_id=tick)
    return SimpleNamespace(tick_id=tick,active_zone_ids=tuple(active),spikes_by_zone=spikes.clone(),
        mesh_winner_zones=result.winner_zone.clone(),mesh_final_source=result.final_source.clone(),mesh_activity=result.activity.clone())


def test_actual_mesh_distinguishes_raw_from_final_and_inactive():
    mesh=CorticalSynapticMesh(2,4,seed=19,connections_per_source=1)
    mesh.zone_targets[:]=torch.arange(4).view(1,4,1)
    first=physical_frame(mesh,1,torch.tensor([[[1.,0,0,0]],[[1.,0,0,0]]]),[0,1])
    # Weaker actual second raw proposal loses to retained state; one zone is inactive.
    second=physical_frame(mesh,2,torch.tensor([[[0.,0,0,0]],[[.01,0,0,0]]]),[1])
    r=audit([first,second],mesh)
    assert r['zones'][0]['exposed_ticks']==1 and r['zones'][1]['exposed_ticks']==2
    assert r['zones'][1]['raw_wins']==1 and r['zones'][1]['recurrent_vetoes']==1
    assert r['zones'][1]['final_wins']==0 and r['zones'][1]['final_win_per_raw']==0
    assert r['zones'][0]['final_wins']==1 and r['ticks_without_final_fresh']==1
    assert r['final_fresh']+r['final_recurrent']+r['final_silent']==8
    assert r['causal_necessity_proven'] is False


def test_actual_integrated_tick_nonmutating_audit():
    c=tiny_core();c.enable_integrated_organism();c.life.training_active=False
    frames=[c.life.tick(c,torch.ones(64)*.1).zone_event_frames[0] for _ in range(3)]
    before=data_sha256(c.export_runtime_state());r=audit(frames,c.moe_cortex.synaptic_mesh)
    assert r['ticks']==3 and data_sha256(c.export_runtime_state())==before
    assert r['count_total']==3*32


@pytest.mark.parametrize('bad',['duplicate','nonconsecutive','fractional','unobserved','impossible_final','impossible_path','bad_activity'])
def test_rejects_bad_physical_receipts(bad):
    m=CorticalSynapticMesh(2,4,seed=19,connections_per_source=1)
    m.zone_targets[:]=torch.arange(4).view(1,4,1)
    f=physical_frame(m,1,torch.tensor([[[1.,0,0,0]],[[0.,0,0,0]]]),[0]);frames=[f]
    if bad=='duplicate':frames=[f,f]
    if bad=='nonconsecutive':frames=[f,SimpleNamespace(**{**vars(f),'tick_id':3})]
    if bad=='fractional':f.tick_id=1.5
    if bad=='unobserved':f.active_zone_ids=(1,)
    if bad=='impossible_final':f.mesh_final_source[0,0]=1
    if bad=='impossible_path':f.mesh_winner_zones[0,1]=0
    if bad=='bad_activity':f.mesh_activity[0,0]=float('nan')
    with pytest.raises(ValueError):audit(frames,m)


def test_missing_exposure_denominator_is_not_zero():
    m=CorticalSynapticMesh(2,4,seed=0,connections_per_source=1)
    f=physical_frame(m,1,torch.zeros(2,1,4),[0]); report=audit([f],m)
    assert report['zones'][1]['exposed_ticks']==0
    assert report['zones'][1]['raw_win_per_reachable'] is None
    assert report['effective_fresh_zone_count'] is None
