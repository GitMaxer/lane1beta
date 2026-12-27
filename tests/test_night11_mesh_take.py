"""Singleton CPU Mesh winner lookup must preserve bytes and native clock."""
from copy import deepcopy
from unittest.mock import patch
import pytest
import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.night11_mesh_take_bench import candidate_take


def reference(spikes, final_source, targets, weights):
    zones=spikes.shape[0]
    selected=(final_source[:,targets]==torch.arange(
        zones,device=spikes.device).view(1,zones,1,1)).permute(1,0,2,3)
    return (spikes.clamp(0,1).unsqueeze(-1)*selected.to(spikes.dtype)
            *weights.unsqueeze(1)).contiguous().mean(dim=1)


def bits_equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('batch',[1,3])
@pytest.mark.parametrize('kind',['dense','sparse','zeros','duplicates','strided','negative_index','nonfinite','signed_zero'])
def test_exact_winner_lookup_bits(batch,kind):
    z,p,k=4,35,3;g=torch.Generator().manual_seed(7)
    sp=torch.randn(z,batch,p,generator=g)
    f=torch.randint(-2,z,(batch,p),generator=g)
    t=torch.randint(p,(z,p,k),generator=g);w=torch.randn(z,p,k,generator=g)
    if kind=='sparse': sp[sp.abs()>.05]=0.
    if kind=='zeros':sp.zero_();f.fill_(-1)
    if kind=='duplicates':t[:,:,1]=t[:,:,0]
    if kind=='strided':
        sp=sp.transpose(1,2).contiguous().transpose(1,2)
        t=t.transpose(1,2).contiguous().transpose(1,2)
        w=w.transpose(1,2).contiguous().transpose(1,2)
    if kind=='negative_index':t[:,:,0]=-1
    if kind=='nonfinite':
        w[0,0,0]=float('inf');w.view(torch.int32)[1,1,1]=0x7FC01234
    if kind=='signed_zero':
        sp.flatten()[::3]=-0.;w.flatten()[::5]=-0.
    bits_equal(reference(sp,f,t,w),candidate_take(sp,f,t,w))


@pytest.mark.parametrize('batch',[1,3])
def test_actual_rolling_owner_full_raw_receipt_and_state(batch):
    a=mc.CorticalSynapticMesh(4,64,seed=12,connections_per_source=4,collect_telemetry=True)
    a.zone_targets[:,:,1]=a.zone_targets[:,:,0]
    a.zone_connection_weights.flatten()[::13]=-0.
    b=deepcopy(a)
    g=torch.Generator().manual_seed(17);candidate=candidate_take
    for tick in range(12):
        events=(torch.rand(4,batch,64,generator=g)<.05).float()
        if tick%4==0:events.zero_()
        elif tick%5==0:events=events[:1].repeat(4,1,1)
        events.flatten()[::17]=-0.
        gates=torch.ones(4) if tick%5==0 else torch.rand(4,generator=g)
        kw=dict(chemistry=None,tick_id=tick,capture_eligibility=True)
        with patch.object(mc,'_zonal_winner_eligibility',candidate):
            pa=a.integrate(events,gates,**kw)
        with patch.object(mc,'_zonal_winner_eligibility',reference):
            pb=b.integrate(events,gates,**kw)
        assert data_sha256(mc.export_runtime_tree(pa))==data_sha256(mc.export_runtime_tree(pb))
        if tick%4==0:
            credit=torch.randn(64,generator=g)
            assert a.learn(credit,dopamine=.7)==b.learn(credit,dopamine=.7)
        assert data_sha256(mc.export_runtime_tree(a))==data_sha256(mc.export_runtime_tree(b))


def test_only_singleton_cpu_new_lookup():
    g=torch.Generator().manual_seed(9);t=torch.randint(32,(4,32,4),generator=g)
    w=torch.rand(4,32,4,generator=g)
    with patch.object(torch,'take',wraps=torch.take) as observed:
        for b in (1,3):
            s=torch.rand(4,b,32,generator=g);f=torch.randint(-2,4,(b,32),generator=g)
            bits_equal(reference(s,f,t,w),candidate_take(s,f,t,w))
        assert observed.call_count==1
