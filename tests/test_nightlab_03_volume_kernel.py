"""Night Lab 03 source stencil conservation and native volume admission."""
import math
import pytest
import torch
from ziwago.chemistry.volume import VolumeTransmission
from test_wave30_physics_contracts import digest


def corrupt(v,key):
    if key=='mass_high':v.kernel.mul_(2)
    elif key=='mass_low':v.kernel.mul_(.5)
    elif key=='zero':v.kernel.zero_()
    elif key=='negative_masked':
        v.kernel.zero_();v.kernel[0]=-.25;v.kernel[1]=1.25
        v.no.fill_(10.)
    elif key=='nan':v.kernel[0]=float('nan')
    elif key=='inf':v.kernel[0]=float('inf')
    elif key=='radius':v.radius+=1
    elif key=='rank':v.kernel=v.kernel.unsqueeze(0)
    elif key=='bool_radius':v.radius=True
    elif key=='integer':v.kernel=torch.ones_like(v.kernel,dtype=torch.int64)
    elif key=='tiny_negative':
        v.kernel=v.kernel.double();v.kernel[0]=-1e-50;v.kernel[1]=1.;v.kernel[2]=0.
    else:raise AssertionError(key)


@pytest.mark.parametrize('bad',['mass_high','mass_low','zero','negative_masked','nan','inf','radius','rank','bool_radius','integer','tiny_negative'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('emission',[False,True])
def test_invalid_raw_stencil_rejects_before_any_field_write(bad,packed,emission,monkeypatch):
    v=VolumeTransmission(9,radius=1)
    monkeypatch.setattr(v,'_use_packed_checks',lambda device:packed)
    corrupt(v,bad);before=digest(v)
    ca=torch.zeros((2,9),dtype=torch.float16 if bad=='tiny_negative' else torch.float32)
    if emission:ca[:,4]=1.
    with pytest.raises(ValueError,match='kernel|stencil|negative field'):
        v.step(ca,torch.zeros_like(ca))
    assert digest(v)==before


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
@pytest.mark.parametrize('packed',[False,True])
def test_normalized_kernel_roundtrip_dtype_remains_supported(dtype,packed,monkeypatch):
    v=VolumeTransmission(33,radius=4)
    monkeypatch.setattr(v,'_use_packed_checks',lambda device:packed)
    v.kernel=v.kernel.to(dtype)
    x=torch.zeros(33);x[16]=1.
    out=v.step(x,torch.zeros_like(x),dt_ms=1.)
    assert (out>=0).all()
    nominal=v.tau_no*(1-math.exp(-1/v.tau_no))
    assert float(out.double().sum())==pytest.approx(nominal*float(v.kernel.double().sum()),rel=4e-7)


def test_valid_kernel_change_is_not_silently_renormalized_or_cached():
    v=VolumeTransmission(9,radius=1)
    x=torch.zeros(9);x[4]=1.
    v.step(x,torch.zeros_like(x))
    v.kernel.data.mul_(2.)  # bypass torch storage version; cannot trust cache
    before=digest(v)
    with pytest.raises(ValueError,match='unit mass'):
        v.step(x,torch.zeros_like(x))
    assert digest(v)==before


def test_zero_duration_still_returns_existing_field_without_admission():
    v=VolumeTransmission(9,radius=1)
    v.kernel.mul_(2.);before=digest(v)
    assert v.step(None,None,dt_ms=0.) is v.no and digest(v)==before


def test_real_atomic_tick_rejects_bad_stencil_and_restores_all_physical_owners():
    from test_scco_integration import reduced
    from ziwago.organism.trainer_handoff import data_sha256
    core=reduced(37,zones=2,width=32);core.learning_enabled=False
    core.life.volume.kernel.mul_(2.)
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match='unit mass'):
        core.life.atomic_tick(core,torch.ones(64),route_lock_ids=[0,1])
    assert core.life.torn_tick_report is None
    assert data_sha256(core.export_runtime_state())==before
    core.life.volume.kernel.mul_(.5)
    core.life.atomic_tick(core,torch.ones(64),route_lock_ids=[0,1])
    assert core.chemistry.tick==1


def test_default_tick_keeps_fail_stop_contract_for_late_invalid_volume_owner():
    from test_scco_integration import reduced
    core=reduced(37,zones=2,width=32);core.learning_enabled=False
    core.life.volume.kernel.mul_(2.)
    previous=digest(core.life.volume)
    with pytest.raises(ValueError,match='unit mass'):
        core.life.tick(core,torch.ones(64),route_lock_ids=[0,1])
    assert digest(core.life.volume)==previous
    assert core.life.torn_tick_report is not None
    with pytest.raises(RuntimeError,match='torn|inconsistent'):
        core.life.tick(core,torch.ones(64),route_lock_ids=[0,1])
