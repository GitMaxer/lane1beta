"""TRN max-positive relative priority: native FO and cortical seam."""
import math
import pytest
import torch

from test_scco_integration import reduced
from ziwago.thalamus.trn import TRN
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def sha(owner):return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize('exp',[-28,-30,-70,-100,-126,-147])
def test_relative_trn_profile_invariance_even_below_old_epsilon(exp):
    base=torch.tensor([0.,.25,.5,1.],dtype=torch.float32)
    scaled=base*2.**exp
    if not torch.equal(scaled/scaled.max(),base):
        pytest.skip('Chosen profile not representable on this FP32 backend')
    a,b=TRN(4),TRN(4)
    for i in range(12):
        l6=torch.tensor([.1,.2,.3,.4])*(i+1)/12.
        sensory=torch.tensor([.8,.7,.5,.4])*(12-i)/12.
        x=a.step(l6,base,sensory_drive=sensory,vigilance=.5)
        y=b.step(l6,scaled,sensory_drive=sensory,vigilance=.5)
        assert torch.equal(x,y)
        assert sha(a)==sha(b)
        assert float(y[0])==0.
        assert bool(torch.isfinite(y).all()) and float(y.min())>=0. and float(y.max())<=1.


@pytest.mark.parametrize('priority',[None,[0.,0.,0.,0.],[-1.,-2.,0.,-4.],[1e-20]*4,[1.]*4])
def test_zero_negative_and_uniform_priority_preserve_neutral_path(priority):
    a,b=TRN(4),TRN(4)
    l6=torch.tensor([.2,.3,.4,.5]);sensory=torch.ones(4)
    p=None if priority is None else torch.tensor(priority)
    assert torch.equal(a.step(l6,sensory_drive=sensory),
                       b.step(l6,p,sensory_drive=sensory))
    assert sha(a)==sha(b)


def _physical_fixture(profile):
    c=reduced(seed=314,zones=3,width=32)
    c.learning_enabled=False;c.life.training_active=False
    c.life.ast_priority=profile.clone()
    out=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    assert c.chemistry.tick==c.moe_cortex.global_clock_tick==out.zone_event_frames[0].tick_id==1
    return c,out


def test_native_trn_tiny_nonuniform_profile_reaches_fo_and_cortical_afferents():
    p=torch.tensor([0.,.5,1.,.25]).repeat(16)
    a,oa=_physical_fixture(p)
    b,ob=_physical_fixture(p*2.**-30)
    z,oz=_physical_fixture(torch.zeros_like(p))
    assert torch.equal(a.life.trn.gate,b.life.trn.gate)
    assert sha(a.life.trn)==sha(b.life.trn)
    assert sha(a.life.fo)==sha(b.life.fo)
    assert b.life.fo._gate is b.life.trn.gate
    assert a.life.last_relay_norm==b.life.last_relay_norm
    assert a.life.last_relay_norm==pytest.approx(.6252755522727966)
    assert z.life.last_relay_norm==pytest.approx(1.0915706157684326)
    assert not torch.equal(z.life.trn.gate,b.life.trn.gate)
    assert int(torch.count_nonzero(b.life.trn.gate==0.))==16
    assert int(torch.count_nonzero(z.life.trn.gate==0.))==0
    assert set(oa.active_expert_ids)==set(ob.active_expert_ids)==set(oz.active_expert_ids)
    for cid in oa.active_expert_ids:
        fa=a.moe_cortex.columns[cid]._last_x_ff
        fb=b.moe_cortex.columns[cid]._last_x_ff
        fz=z.moe_cortex.columns[cid]._last_x_ff
        assert torch.equal(fa,fb)
        assert torch.equal(fb[0],b.life.trn.gate)  # x=1; initially no HO feedback
        assert int(torch.count_nonzero(fb==0.))==16
        assert int(torch.count_nonzero(fz==0.))==0
    # Deliberately do NOT require identical complete organisms for scaling:
    # AST's separate direct routing_bias branch is absolute, not TRN's
    # relative priority branch, even for an explicitly locked expert set.
    assert not torch.equal(oa.gating_weights,ob.gating_weights)


def test_tiny_profile_retains_zero_sectors_after_tonic_and_boundary_burst():
    from ziwago.thalamus.relay import ThalamusFO
    a,b=TRN(4),TRN(4);fa,fb=ThalamusFO(4),ThalamusFO(4)
    profile=torch.tensor([0.,.5,1.,.25])
    x=torch.tensor([[.1,.2,.3,.4]])
    for boundary in (False,True,False):
        fa.gate=a.step(torch.ones(4),profile,sensory_drive=x[0])
        fb.gate=b.step(torch.ones(4),profile*2.**-30,sensory_drive=x[0])
        if boundary:fa.mark_phrase_boundary();fb.mark_phrase_boundary()
        pa=fa.step(x,ach=.4,ne=.3);pb=fb.step(x,ach=.4,ne=.3)
        assert torch.equal(pa,pb) and float(pb[0,0])==0.
        assert sha(fa)==sha(fb)
