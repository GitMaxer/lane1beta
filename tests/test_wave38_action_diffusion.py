"""Wave38 exact sampled leaky diffusion and owner-state admission."""
import math
import pytest
import torch

from ziwago.action.contextual import ContextualActionGate, ActionGateConfig
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def gate(**cfg):
    return ContextualActionGate(3,4,cfg=ActionGateConfig(**cfg))


def sha(g):
    return data_sha256(export_runtime_tree(g))


def tick(g,dt=1.,evidence=None,**kw):
    if evidence is None:evidence=torch.tensor([0.,1.,0.])
    return g.step(torch.ones(4),evidence,modulators={},dt_ms=dt,**kw)


@pytest.mark.parametrize('rate,dt',[(1.,4.),(50.,100.),(1000.,1000.)])
def test_exact_leaky_diffusion_endpoint_same_generator(rate,dt):
    g=gate(drift_gain=0.,leak_rate=rate,sigma=.02,decision_threshold=10.)
    rng=torch.Generator().set_state(g.generator.get_state())
    z=torch.randn(1,generator=rng,dtype=torch.float64)
    expected=z*.02*math.sqrt(-math.expm1(-2*rate*dt/1000)/(2*rate))
    tick(g,dt)
    torch.testing.assert_close(g.acc[1:2],expected,atol=1e-15,rtol=1e-13)
    assert torch.equal(rng.get_state(),g.generator.get_state())
    assert g.acc[0]==g.acc[2]==0.


@pytest.mark.parametrize('field,value',[
    ('elapsed_ms',1.e20),('next_decision_id',2**63),
    ('acc',torch.tensor([0.,float('nan'),0.],dtype=torch.float64)),
    ('w_v',torch.full((4,),float('nan'),dtype=torch.float64)),
    ('gpe',torch.full((3,),1.5,dtype=torch.float64)),
])
def test_corrupt_physical_owner_rejects_before_clock_rng_or_state(field,value):
    g=gate(sigma=.1)
    setattr(g,field,value)
    before=sha(g)
    with pytest.raises((TypeError,ValueError)):
        tick(g)
    assert sha(g)==before


@pytest.mark.parametrize('field,value',[('age_ms',float('nan')),('action',9),('decision_id',True)])
def test_bad_held_ticket_cannot_advance_clock_or_expire(field,value):
    g=gate();out=tick(g,50.,learn=True);assert out['new_commit']
    g.pending[field]=value
    before=sha(g)
    with pytest.raises((TypeError,ValueError)):
        tick(g)
    assert sha(g)==before


def test_boolean_restored_ticket_cannot_deliver_reward_as_integer_id():
    g=gate();out=tick(g,50.,learn=True);assert out['decision_id']==1
    g.pending['decision_id']=True
    before=sha(g); delivered=[]
    with pytest.raises((TypeError,ValueError)):
        g.settle(1,.5,_admit_rpe=delivered.append)
    assert delivered==[] and sha(g)==before


def test_positive_dt_underflow_to_zero_seconds_rejected():
    g=gate();before=sha(g)
    with pytest.raises(ValueError):
        tick(g,float.fromhex('0x0.0000000000001p-1022'))
    assert sha(g)==before


def test_exact_diffusion_variance_composes_for_fixed_inputs():
    from ziwago.action.contextual import _leaky_diffusion_time
    for rate in (0.,1e-300,.1,2.,1000.):
        q=_leaky_diffusion_time(rate,.1)
        fine=_leaky_diffusion_time(rate,.01)
        reconstructed=sum(math.exp(-2*rate*.01*i)*fine for i in range(10))
        assert q==pytest.approx(reconstructed,rel=1e-12,abs=1e-15)
