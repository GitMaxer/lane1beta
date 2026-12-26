from types import SimpleNamespace
import pytest
import torch
from ziwago.cognition.language.trace_capture import _zone_frame_rows,_zone_frame_rows_reference,validate_zonal_destination_support
from ziwago.organism.trainer_handoff import data_sha256


def test_real_native_zone_capture_batch_parity():
    from test_v19_spiking_language import tiny_core
    core=tiny_core();core.moe_cortex.capture_zone_afferents=True;frames=[]
    loop=SimpleNamespace(moe_cortex=core.moe_cortex,mesh_population_size=core.moe_cortex.neurons_per_column)
    for _ in range(6):
        o=core.life.tick(core,torch.ones(64));frames.extend(o.zone_event_frames)
        before=data_sha256(core.export_runtime_state())
        validate_zonal_destination_support(loop,o)
        assert before==data_sha256(core.export_runtime_state())
    before=data_sha256(core.export_runtime_state())
    out=SimpleNamespace(zone_event_frames=frames)
    old,new=_zone_frame_rows_reference(loop,out),_zone_frame_rows(loop,out)
    assert len(old)==len(new)==6
    for a,b in zip(old,new):
        assert a.keys()==b.keys()
        for k in a:assert torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) else a[k]==b[k]
    assert before==data_sha256(core.export_runtime_state())


def test_strict_support_rejects_wrong_destination():
    z,n=2,4
    mesh=SimpleNamespace(zone_targets=torch.arange(n).view(1,n,1).expand(z,-1,-1).clone(),zone_connection_weights=torch.ones(z,n,1))
    loop=SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=z,synaptic_mesh=mesh),mesh_population_size=n)
    s=torch.zeros(z,1,n);s[0,0,0]=1
    frame=SimpleNamespace(mesh_final_source=torch.tensor([[0,-1,-1,-1]]),mesh_activity=torch.tensor([[1.,0.,0.,0.]]),spikes_by_zone=s)
    out=SimpleNamespace(zone_event_frames=[frame]);validate_zonal_destination_support(loop,out)
    frame.mesh_final_source=torch.tensor([[-1,0,-1,-1]]);frame.mesh_activity=torch.tensor([[0.,1.,0.,0.]])
    with pytest.raises(ValueError,match='cortical edge'):validate_zonal_destination_support(loop,out)


def test_batched_limit_and_independent_rows():
    z,n=2,32;loop=SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=z),mesh_population_size=n)
    frames=[]
    for i in range(65):
        s=torch.zeros(z,1,n);s[0,0,i%n]=1;a=torch.zeros(z,1,64);a[0,0,i%64]=1
        frames.append(SimpleNamespace(tick_id=i,active_zone_ids=(0,),spikes_by_zone=s,zone_afferents=a,router_input=torch.ones(1,64),chemistry=SimpleNamespace(tick_id=i,phase='WAKE')))
    out=SimpleNamespace(zone_event_frames=frames);old=_zone_frame_rows_reference(loop,out);new=_zone_frame_rows(loop,out)
    for a,b in zip(old,new):
        assert all(torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) else a[k]==b[k] for k in a)
    new[0]['spikes'].zero_()
    assert frames[0].spikes_by_zone.any() and new[1]['spikes'].any()
    frames[5].spikes_by_zone[1,0,0]=1
    with pytest.raises(ValueError,match='Dormant zone'):_zone_frame_rows(loop,out)
