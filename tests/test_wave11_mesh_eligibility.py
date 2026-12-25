from copy import deepcopy
import pytest
import torch
from ziwago.cortex import moe_cortex as mc

def reference(spikes, final_source, targets, weights):
    return torch.stack([spikes[z].clamp(0.,1.).unsqueeze(-1)
                        * (final_source == z)[:, targets[z]].to(spikes.dtype)
                        * weights[z] for z in range(spikes.shape[0])]).mean(dim=1)

@pytest.mark.parametrize('zones,batch,pop,k',[(1,1,16,2),(4,3,32,4),(16,8,1024,4)])
def test_exact_winner_eligibility(zones,batch,pop,k):
    g=torch.Generator().manual_seed(7)
    sp=torch.randn(zones,batch,pop,generator=g)
    source=torch.randint(-2,zones,(batch,pop),generator=g)
    target=torch.randint(pop,(zones,pop,k),generator=g)
    weights=torch.rand(zones,pop,k,generator=g)
    assert torch.equal(mc._zonal_winner_eligibility(sp,source,target,weights),reference(sp,source,target,weights))

def test_native_rolling_mesh_exact(monkeypatch):
    g=torch.Generator().manual_seed(9)
    a=mc.CorticalSynapticMesh(n_zones=4,n_population=32,seed=3,connections_per_source=4,collect_telemetry=True)
    b=deepcopy(a)
    fast=mc._zonal_winner_eligibility
    for tick in range(128):
        sp=torch.rand(4,3,32,generator=g) if tick%4 else torch.zeros(4,3,32)
        gates=torch.rand(4,generator=g) if tick%7 else torch.ones(4)
        if tick%9==0:sp=sp[0:1].repeat(4,1,1)
        kw=dict(chemistry=None,tick_id=tick,capture_eligibility=tick%2==0)
        monkeypatch.setattr(mc,'_zonal_winner_eligibility',fast)
        p=a.integrate(sp,gates,**kw)
        monkeypatch.setattr(mc,'_zonal_winner_eligibility',reference)
        q=b.integrate(sp,gates,**kw)
        for name,val in vars(p).items():
            other=getattr(q,name)
            if torch.is_tensor(val):assert torch.equal(val,other),name
            elif isinstance(val,dict):assert val==other,name
            else:assert val==other,name
        if tick % 5 == 0:
            credit = torch.randn(32, generator=g)
            assert a.learn(credit, dopamine=.7) == b.learn(credit, dopamine=.7)
        for n in ('eligibility','recurrent_eligibility','population_state','zone_connection_weights','recurrent_connection_weights'):
            assert torch.equal(getattr(a,n),getattr(b,n)),n

def test_dense_connector_asymmetric_duplicate_tile():
    a=mc.BlockSparse32x32Connector(n_pre=64,n_post=64,block_size=8,active_blocks_per_row=4,crossover_density=.75,seed=9)
    b=deepcopy(a);b.crossover_density=.45
    a.block_weights.zero_();a.block_weights[0,0,1,2]=3.
    a.col_indices[0,1]=a.col_indices[0,0];a.block_weights[0,1,1,2]=5.
    b.block_weights.copy_(a.block_weights);b.col_indices.copy_(a.col_indices)
    x=torch.zeros(1,64);x[0,int(a.col_indices[0,0])*8+1]=1.
    expected=torch.zeros_like(x);expected[0,2]=8.
    assert torch.equal(a.forward(x),expected)
    assert torch.equal(b.forward(x),expected)
