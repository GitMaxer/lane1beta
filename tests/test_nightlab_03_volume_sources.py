"""Night Lab 03: preserve representable held H2S input through extreme kinetics."""
import math
import pytest
import torch
from ziwago.chemistry.volume import VolumeTransmission
from test_wave30_physics_contracts import digest


@pytest.mark.parametrize('dtype,tau,dt',[(torch.float16,1e9,10.),(torch.float16,1e9,100.),
    (torch.bfloat16,1e40,1e33),(torch.float32,1e40,1e33),(torch.float32,1e50,1e41)])
@pytest.mark.parametrize('packed',[False,True])
def test_finite_held_h2s_survives_intermediate_overflow(dtype,tau,dt,packed,monkeypatch):
    v=VolumeTransmission(3,radius=0,h2s_tau=tau)
    monkeypatch.setattr(v,'_use_packed_checks',lambda device:packed)
    x=torch.tensor([.25,0.,.125],dtype=dtype)
    v.step(torch.zeros_like(x),x,dt)
    integral=tau*(-math.expm1(-dt/tau))
    ref=(x.double()*(.001*integral)).to(dtype)
    assert bool(torch.isfinite(ref).all()) and ref[0]>0
    torch.testing.assert_close(v.h2s,ref,rtol=0,atol=0)
    assert torch.equal(v.no,torch.zeros_like(x)) and not bool(v.attract_dur.any())


@pytest.mark.parametrize('packed',[False,True])
def test_true_overflow_still_rejects_all_fields_after_widened_source(packed,monkeypatch):
    v=VolumeTransmission(3,radius=0,h2s_tau=1e50)
    monkeypatch.setattr(v,'_use_packed_checks',lambda device:packed)
    x=torch.full((3,),.25);before=digest(v)
    with pytest.raises(ValueError,match='nonfinite field'):
        v.step(torch.zeros_like(x),x,1e45)
    assert digest(v)==before


def test_finite_existing_half_trajectory_not_recomputed_in_exceptional_config():
    # Tau exceeds FP16 range but its legacy intermediate remains representable.
    v=VolumeTransmission(3,radius=0,h2s_tau=1e6)
    x=torch.tensor([.25,.125,0.],dtype=torch.float16)
    old=x*.001*v.tau_h2s*(1.-math.exp(-1./v.tau_h2s))
    assert bool(torch.isfinite(old).all())
    v.step(torch.zeros_like(x),x,1.)
    assert torch.equal(v.h2s,old)
