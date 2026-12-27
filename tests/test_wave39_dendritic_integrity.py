"""Wave39 real dendritic-owner credit and admission regressions."""
import pytest
import torch

from ziwago.core.dendrite import DendriticTree
from test_wave30_physics_contracts import digest


def _tree():
    tree=DendriticTree(2,3,n_branch=3,seed=8)
    tree.step(torch.tensor([[.3,.5,.7]]),torch.ones(1,2))
    return tree


@pytest.mark.parametrize('bad,value',[('f_mod',float('nan')),('eta',float('nan')),('eta',1e300)])
def test_bad_dendritic_learning_scalar_no_partial_weights(bad,value):
    t=_tree()
    before=digest(t)
    args=dict(error=torch.ones(1,2),x_in=torch.ones(1,3),apical_error=torch.ones(1,2))
    args[bad]=value
    with pytest.raises(ValueError,match=bad):
        t.learn(**args)
    assert digest(t)==before


@pytest.mark.parametrize('part',['x_in','error','apical_error'])
def test_nonfinite_dendritic_teaching_candidate_rejects_all_writes(part):
    t=_tree()
    before=digest(t)
    args=dict(error=torch.ones(1,2),x_in=torch.ones(1,3),apical_error=torch.ones(1,2))
    args[part].flatten()[0]=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):
        t.learn(**args)
    assert digest(t)==before


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_mixed_dendritic_teaching_matches_explicit_master_events(dtype):
    a,b=_tree(),_tree()
    x=torch.tensor([[.13,.37,.21]],dtype=dtype)
    error=torch.tensor([[.43,-.17]],dtype=dtype)
    apical=torch.tensor([[.11,.29]],dtype=dtype)
    da=a.learn(error,x,apical_error=apical)
    db=b.learn(error.float(),x.float(),apical_error=apical.float())
    assert da==db and digest(a)==digest(b)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_dendritic_credit_fp32_inside_ambient_cpu_autocast(dtype):
    a,b=_tree(),_tree()
    x=torch.tensor([[.133,.371,.211],[.319,.277,.413]])
    error=torch.tensor([[.433,-.173],[-.183,.397]])
    for tree in (a,b):
        tree.step(x,torch.ones(2,2))
    for _ in range(3):
        # B=2 einsum executes a genuine contraction; the B=1 optimized
        # elementwise path may not autocast and is not an adequate witness.
        with torch.autocast('cpu',dtype=dtype):
            a.learn(error,x,apical_error=error,eta=.05)
        b.learn(error,x,apical_error=error,eta=.05)
    assert digest(a)==digest(b)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_half_dendritic_forward_into_fp32_owner_matches_explicit_widening(dtype):
    a,b=_tree(),_tree()
    x=torch.tensor([[.11,.23,.3],[.4,.51,.61]],dtype=dtype)
    spike=torch.ones(2,2,dtype=dtype)
    apos=torch.full((2,2),-43.7,dtype=dtype)
    oa=a.step(x,spike,apical_potential=apos)
    ob=b.step(x.float(),spike.float(),apical_potential=apos.float())
    assert torch.equal(oa,ob) and digest(a)==digest(b)


@pytest.mark.parametrize('mode',['step','idle','shift'])
def test_dendritic_extreme_time_or_threshold_precedes_any_write(mode):
    t=_tree()
    before=digest(t)
    with pytest.raises(ValueError):
        if mode=='step':t.step(torch.ones(1,3),torch.zeros(1,2),dt=1e300)
        elif mode=='idle':t.advance_idle(1e300)
        else:t.apply_theta_ca_shift(1e300)
    assert digest(t)==before


def test_apical_gate_rejects_nonfinite_candidate_before_weight_write():
    t=_tree()
    before=digest(t)
    with pytest.raises(ValueError,match='nonfinite'):
        t.learn_apical_gate(torch.tensor([[float('nan'),1.]]))
    assert digest(t)==before
