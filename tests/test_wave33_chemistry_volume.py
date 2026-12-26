"""Wave33 narrowly scoped physical volume checks; no new native actuators."""
import math
import pytest
import torch

from ziwago.chemistry.volume import VolumeTransmission


def test_small_positive_diffusion_is_finite_and_local():
    v = VolumeTransmission(7, no_d=1e-300, radius=2)
    torch.testing.assert_close(v.kernel, torch.tensor([0., 0., 1., 0., 0.]), rtol=0, atol=0)
    ca = torch.zeros(7)
    ca[3] = 1.
    v.step(ca, torch.zeros_like(ca))
    assert v.no[3] > 0
    assert torch.count_nonzero(v.no).item() == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tau", [1e30, 1e100])
def test_slow_volume_species_do_not_lose_held_source(dtype, tau):
    v = VolumeTransmission(3, no_tau=tau, h2s_tau=tau, radius=0)
    x = torch.ones(3, dtype=dtype)
    v.step(x, x, 1.)
    torch.testing.assert_close(v.no, x, rtol=1e-6, atol=0.)
    torch.testing.assert_close(v.h2s, x * .001, rtol=1e-6, atol=0.)


def test_tiny_dt_2ag_source_is_positive():
    v = VolumeTransmission(3, radius=0)
    x = torch.ones(3, dtype=torch.float64)
    dt = 1e-15
    v.step(x, x, dt)
    baseline = 1/(1+math.exp(4.))
    expected = ((1/(1+math.exp(-4.))) - baseline) * .02 * dt
    torch.testing.assert_close(v.ecb_field, torch.full_like(x, expected), rtol=1e-12, atol=0.)
    assert (v.no > 0).all() and (v.h2s > 0).all()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("field,bad", [("no",-1e-10), ("ecb_field",2+1e-10), ("last_eject",1+1e-10)])
def test_narrower_dtype_cannot_hide_corrupt_restored_state(field,bad,packed,monkeypatch):
    v = VolumeTransmission(3, radius=0)
    monkeypatch.setattr(v, "_use_packed_checks", lambda device: packed)
    setattr(v, field, torch.full((3,), bad, dtype=torch.float64))
    before = {name: getattr(v,name).clone() for name in ("no","h2s","ecb_field","attract_dur","last_eject")}
    with pytest.raises(ValueError,match=f"invalid {field} state"):
        v.step(torch.ones(2,3,dtype=torch.float16), torch.ones(2,3,dtype=torch.float16))
    for name,value in before.items():
        torch.testing.assert_close(getattr(v,name),value,rtol=0,atol=0)


@pytest.mark.parametrize("field,bad", [("no",float("nan")), ("h2s",float("inf")), ("attract_dur",-1.), ("ecb_field",3.), ("last_eject",2.)])
def test_cpu_extrema_validation_does_not_hide_bad_state(field,bad):
    v = VolumeTransmission(8)
    getattr(v,field)[-1]=bad
    before={n:getattr(v,n).clone() for n in ("no","h2s","ecb_field","attract_dur","last_eject")}
    with pytest.raises(ValueError,match=f"invalid {field} state"):
        v.step(torch.zeros(8),torch.zeros(8))
    for name,value in before.items():
        torch.testing.assert_close(getattr(v,name),value,rtol=0,atol=0,equal_nan=True)


@pytest.mark.parametrize("ca,spikes,match", [(float("nan"),3.,"finite"),(-1.,3.,"ca must be nonnegative"),(1.,1.01,"spikes must be"),(float("inf"),1.,"finite")])
def test_cpu_extrema_input_priority(ca,spikes,match):
    v=VolumeTransmission(3)
    with pytest.raises(ValueError,match=match):
        v.step(torch.full((3,),ca),torch.full((3,),spikes))
    assert torch.count_nonzero(v.no).item()==0


def test_zero_ratio_source_uses_continuous_limit():
    decay, fraction = VolumeTransmission._decay_source(1e-300,1e300)
    assert decay==1 and fraction==0
    assert VolumeTransmission._source_integral(1e-300,1e300,fraction)==1e-300

@pytest.mark.parametrize("axis,bad",[("da_phasic",float("nan")),("da_phasic",float("inf")),
                                    ("da_phasic",3.),("ht",float("nan")),("ht",-1.),("ht",3.)])
def test_reward_rejects_bad_current_axis_without_partial_impulse(axis,bad):
    from ziwago.organism.physiology import OrganismPhysiology
    p=OrganismPhysiology(1)
    setattr(p.s,axis,bad)
    before=(p.s.da_phasic,p.s.ht)
    with pytest.raises((ValueError,TypeError)):
        p.reward(-1.)
    assert p.reward_events==0 and p.last_reward is None
    for a,b in zip(before,(p.s.da_phasic,p.s.ht)):
        assert a==b or (math.isnan(a) and math.isnan(b))


def test_reward_finite_input_saturates_existing_limits_and_receipt():
    from ziwago.organism.physiology import OrganismPhysiology
    p=OrganismPhysiology(1)
    p.reward(-1e308)
    assert p.s.da_phasic == -2 and p.s.ht==2
    assert p.last_reward["da_phasic_delta"] == -2.
    p.reward(1e308)
    assert p.s.da_phasic == 2 and p.last_reward["da_phasic_delta"] == 4.


def test_reward_rejects_unrepresentable_delta_before_mutation():
    from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig
    p=OrganismPhysiology(1,PhysiologyConfig(phasic_limit=1e308,phasic_reward_gain=1e308))
    p.s.da_phasic=-1e308
    with pytest.raises(ValueError,match="receipt"):
        p.reward(2.)
    assert p.s.da_phasic==-1e308 and p.reward_events==0 and p.last_reward is None
