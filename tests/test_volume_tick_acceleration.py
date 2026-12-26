"""Native volume-field parity, guard and ownership tests; no G3 checkpoint."""
import math
from types import SimpleNamespace
import pytest
import torch
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig


@pytest.mark.parametrize('batch',[1,3])
@pytest.mark.parametrize('silent',[False,True])
def test_single_normalization_matches_all_legacy_zone_slices(batch,silent,monkeypatch):
    n,z=19,16;v=VolumeTransmission(n*z,radius=2)
    g=torch.Generator().manual_seed(7)
    shape=(n*z,) if batch==1 else (batch,n*z)
    v.no=torch.zeros(shape) if silent else torch.rand(shape,generator=g)
    v.last_eject=torch.rand(shape,generator=g)
    reference=[v.zone_fields(i*n,n) for i in range(z)]
    orig=v.ltp_field;calls=[]
    def counted():
        calls.append(1);return orig()
    monkeypatch.setattr(v,'ltp_field',counted)
    actual=v.cortical_actuator_fields(z,n)
    assert len(calls)==1
    for (no,eject),r in zip(actual,reference):
        assert torch.equal(no,r['no_ltp']) and torch.equal(eject,r['eject'])
    before=v.no.clone();second=actual[1][0].clone()
    actual[0][0].fill_(123.)
    assert torch.equal(v.no,before) and torch.equal(actual[1][0],second)
    # Ejection retains original view semantics; no persisted NO cache.
    v.last_eject[...,0]=0.123
    assert actual[0][1][...,0].eq(v.last_eject[...,0]).all()
    with pytest.raises(ValueError,match='exactly partition'):
        v.cortical_actuator_fields(z-1,n)


def _reference_step(v,ca,spikes,dt):
    """Previous physical expressions on already validated [B,N] fixtures."""
    emit=(ca>.5).to(ca.dtype)*ca
    d=math.exp(-dt/v.tau_no);no=v.no*d
    if bool(emit.any()):
        no=no+torch.nn.functional.conv1d(emit.unsqueeze(1),v.kernel.to(emit).view(1,1,-1),padding=v.radius).squeeze(1)*(v.tau_no*(1-d))
    d=math.exp(-dt/v.tau_h2s)
    h2s=v.h2s*d+spikes*.001*v.tau_h2s*(1-d)
    d=math.exp(-dt/10000.)
    baseline=torch.sigmoid(torch.full_like(ca,-4.))
    rate=(torch.sigmoid((ca-.5)*8.)-baseline).clamp_min(0.)*.02
    ecb=(v.ecb_field*d+rate*10000.*(1-d)).clamp(0,2)
    dur=torch.where(spikes>.5,v.attract_dur+dt,torch.zeros_like(v.attract_dur))
    eject=(dur>200).to(ecb.dtype)*ecb;last=eject.clamp(0,1)
    if bool(eject.any()):dur*=1-last
    for k,t in zip(('no','h2s','ecb_field','attract_dur','last_eject'),(no,h2s,ecb,dur,last)):
        setattr(v,k,t)


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_volume_physics_exact_trajectory_against_previous_expressions(device):
    v=VolumeTransmission(32,radius=3);ref=VolumeTransmission(32,radius=3)
    g=torch.Generator().manual_seed(123)
    for key in ('no','h2s','ecb_field','attract_dur','last_eject'):
        t=torch.rand(2,32,generator=g).to(device)
        if key=='attract_dur':t*=250
        setattr(v,key,t.clone());setattr(ref,key,t.clone())
    for i,dt in enumerate([1.,1.,.5,2.,10.,205.,1.,1.]):
        ca=torch.rand(2,32,generator=g).to(device) if i%2 else torch.zeros(2,32,device=device)
        spikes=torch.randint(0,2,(2,32),generator=g).float().to(device)
        v.step(ca,spikes,dt);_reference_step(ref,ca,spikes,dt)
        for key in ('no','h2s','ecb_field','attract_dur','last_eject'):
            assert torch.equal(getattr(v,key),getattr(ref,key)),key


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_bad_late_state_remains_atomic(device):
    v=VolumeTransmission(8,radius=1);v.last_eject[0]=1.01
    before={k:getattr(v,k).clone() for k in ('no','h2s','ecb_field','attract_dur','last_eject')}
    with pytest.raises(ValueError,match='last_eject'):
        v.step(torch.ones(2,8,device=device),torch.ones(2,8,device=device))
    for k,t in before.items():assert torch.equal(getattr(v,k),t)
    with pytest.raises(ValueError,match='spikes must be in'):
        v.step(torch.ones(2,8,device=device),torch.ones(2,8,device=device)*2)
    for k,t in before.items():assert torch.equal(getattr(v,k),t)


def test_integrated_distribution_normalizes_once(monkeypatch):
    org=IntegratedOrganism(2,64,32,cfg=IntegrationConfig())
    cols=[SimpleNamespace(pyr=SimpleNamespace(ca=torch.full((1,32),.8)),_last_s=torch.ones(1,32)) for _ in range(2)]
    core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=cols))
    orig=org.volume.ltp_field;calls=[]
    def counted():calls.append(1);return orig()
    monkeypatch.setattr(org.volume,'ltp_field',counted)
    org._distribute_volume_fields(core,SimpleNamespace(active_expert_ids=[0]))
    assert len(calls)==1
    for i,col in enumerate(cols):
        old=org.volume.zone_fields(i*32,32)
        assert torch.equal(col._no_ltp_field,old['no_ltp'])
        assert torch.equal(col._vol_eject,old['eject'])
