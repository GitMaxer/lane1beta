"""Wave36 native source/phase/receptor regressions and offline boundaries."""
import math
import pytest
import torch
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.organism.physiology import OrganismPhysiology
from tools.probes.conservative_volume_boundary import source_blur, finite_volume_diffusion_step


@pytest.mark.parametrize("packed",[False,True])
@pytest.mark.parametrize("dtype,ca",[(torch.float32,1e-9),(torch.float16,1e-5),(torch.bfloat16,1e-5)])
def test_positive_lost_2ag_source_is_recovered(dtype,ca,packed,monkeypatch):
    v=VolumeTransmission(3,radius=0)
    monkeypatch.setattr(v,"_use_packed_checks",lambda device:packed)
    x=torch.tensor([ca,0.,1.],dtype=dtype)
    v.step(x,torch.zeros_like(x),dt_ms=1000.)
    b=1./(1.+math.exp(4.))
    ed=math.expm1(8.*float(x[0]))
    integral=10000.*-math.expm1(-.1)
    reference=torch.tensor(.02*integral*b*(1-b)*ed/(1+b*ed),dtype=dtype)
    assert reference>0
    torch.testing.assert_close(v.ecb_field[0],reference,rtol=0,atol=0)
    assert float(v.ecb_field[1])==0.


@pytest.mark.parametrize("packed",[False,True])
def test_subnormal_half_spike_held_source_not_lost(packed,monkeypatch):
    v=VolumeTransmission(3,radius=0)
    monkeypatch.setattr(v,"_use_packed_checks",lambda device:packed)
    sp=torch.tensor([1e-5,0.,1.],dtype=torch.float16)
    v.step(torch.zeros_like(sp),sp,dt_ms=1000.)
    integral=60000.*-math.expm1(-1000./60000.)
    reference=torch.tensor(float(sp[0])*0.001*integral,dtype=sp.dtype)
    assert reference>0
    torch.testing.assert_close(v.h2s[0],reference,rtol=0,atol=0)
    assert float(v.h2s[1])==0.


@pytest.mark.parametrize("packed",[False,True])
def test_finite_negative_candidate_is_not_committed(packed,monkeypatch):
    v=VolumeTransmission(3,radius=0)
    monkeypatch.setattr(v,"_use_packed_checks",lambda device:packed)
    v.kernel.fill_(-1.)
    saved={name:getattr(v,name).clone() for name in ("no","h2s","ecb_field","attract_dur","last_eject")}
    with pytest.raises(ValueError,match="negative field"):
        v.step(torch.ones(2,3),torch.ones(2,3))
    for k,t in saved.items():torch.testing.assert_close(getattr(v,k),t,rtol=0,atol=0)


@pytest.mark.parametrize("field,bad",[("zone_atp",float("nan")),("zone_ado",-0.1),("zone_ado",float("inf")),
                                  ("process_s",float("nan")),("phase_elapsed_ms",float("nan")),("phase","invalid"),("is_awake",False)])
def test_invalid_owned_phase_or_pool_rejected_pre_tick(field,bad):
    p=OrganismPhysiology(1)
    if field in ("zone_atp","zone_ado"):getattr(p,field)[0]=bad
    else:setattr(p,field,bad)
    before=p.zone_load.clone()
    with pytest.raises(ValueError):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and not p.last_inputs
    torch.testing.assert_close(p.zone_load,before,rtol=0,atol=0)


@pytest.mark.parametrize("method,field,bad",[
    ("nmda_gain","glycine",float("nan")),("nmda_gain","d_serine",-.5),
    ("p_release_scale","npy",float("nan")),("p_release_scale","dynorphin",-.5),
    ("disinhibition","enkephalin",float("nan")),("disinhibition","beta_endorphin",3.),
])
def test_bad_restored_receptor_level_cannot_look_plausible(method,field,bad):
    c=ExtendedChemistry();setattr(c.l,field,bad)
    with pytest.raises(ValueError,match=field):
        getattr(c,method)()


@pytest.mark.parametrize("n,pos",[(64,0),(64,32),(64,63),(1,0),(3,1)])
def test_offline_source_boundary_conservation(n,pos):
    v=VolumeTransmission(n)
    s=torch.zeros(n,dtype=torch.float64);s[pos]=1.
    before=s.clone()
    open_field=source_blur(s,v.kernel,boundary="open")
    # Open policy corresponds to the current native source blur.
    native=v.step(s,torch.zeros_like(s),dt_ms=1.)
    integral=v.tau_no*(1.-math.exp(-1./v.tau_no))
    torch.testing.assert_close(open_field,native/integral,rtol=1e-13,atol=1e-15)
    for policy in ("renormalize","reflect"):
        out=source_blur(s,v.kernel,boundary=policy)
        assert float(out.sum())==pytest.approx(float(v.kernel.double().sum()),rel=1e-13)
        assert (out>=0).all()
    if pos==0 and n==64:assert float(open_field.sum())<.54
    assert torch.equal(s,before)


@pytest.mark.parametrize("boundary",["reflect","absorbing"])
def test_offline_face_flux_is_positive_and_closes_mass_ledger(boundary):
    c=torch.zeros(64,dtype=torch.float64);c[0]=1.
    before=c.clone()
    for _ in range(50):
        out,r=finite_volume_diffusion_step(c,diffusion=.33,dt=1.,boundary=boundary)
        assert (out>=0).all() and abs(r["closure_residual"])<1e-14
        if boundary=="reflect":assert r["outward_boundary_flux"]==0 and abs(float(out.sum())-1.)<1e-14
        else:assert r["outward_boundary_flux"]>=0 and float(out.sum())<=float(c.sum())+1e-14
        c=out
    assert before.sum()==1. and before[0]==1.
    if boundary=="absorbing":assert float(c.sum())<.3


def test_offline_diffusion_courant_above_positivity_limit_rejected():
    with pytest.raises(ValueError,match="positivity"):
        finite_volume_diffusion_step(torch.ones(3),diffusion=.6,dt=1.)

@pytest.mark.parametrize("field,bad",[("glycine",float("nan")),("histamine",float("inf")),("g_e2",float("nan"))])
def test_bad_extended_pool_admitted_before_any_axis_write(field,bad):
    c=ExtendedChemistry()
    owner=c if field=="g_e2" else c.l
    setattr(owner,field,bad)
    before=vars(c.l).copy()
    with pytest.raises(ValueError,match=field):
        c.update(.4,.5,.5,.5,.5,.5)
    for k,value in before.items():
        current=getattr(c.l,k)
        assert current==value or (math.isnan(current) and math.isnan(value))
