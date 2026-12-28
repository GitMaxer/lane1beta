import math
import pytest
import torch
from ziwago.research.cascading_credit import CreditTraceBank,fit_age_readout
from tools.probes.deep_research_v_cascading_credit import tournament


def test_chain_exact_kernel_and_semigroup_with_signed_impulse():
    x=torch.tensor([1.,-2.],dtype=torch.float64)
    a=CreditTraceBank((2,),mode="cascade",taus=(8.,))
    b=CreditTraceBank((2,),mode="cascade",taus=(8.,))
    a.update(1,x);a.update(25)
    b.update(1,x);b.update(10);b.update(25)
    oracle=torch.stack([x*math.exp(-3)*3**k/math.factorial(k) for k in range(5)])
    assert torch.allclose(a.state,oracle,atol=1e-14)
    assert torch.allclose(a.state,b.state,atol=1e-14)
    assert a.state_bytes==CreditTraceBank((2,),mode="parallel",taus=(1.,2.,3.,4.,5.)).state_bytes


def test_reject_duplicate_nonfinite_without_partial_transition():
    a=CreditTraceBank((2,),mode="parallel",taus=(1.,2.,3.,4.,5.))
    a.update(1,torch.ones(2));old=a.state.clone()
    for tick,x in ((1,None),(2,torch.tensor([float("nan"),1.])),(2,torch.ones(3))):
        with pytest.raises(ValueError):a.update(tick,x)
        assert a.tick==1 and torch.equal(a.state,old)


def test_train_age_calibration_rejects_unseen_and_mixed_geometry():
    target=torch.tensor([1.,-1.],dtype=torch.float64)
    state=target[None]
    model=fit_age_readout([(8,state,target)],ridge=.001)
    assert torch.allclose(model.predict(state,age=8),target,atol=.002)
    with pytest.raises(ValueError):model.predict(state,age=9)
    with pytest.raises(ValueError):fit_age_readout([(8,state,target),(8,state.repeat(2,1),target)])


def test_actual_native_increment_aging_and_matched_shadow():
    r=tournament(487,0,40,"adjacent")
    assert len(r["events"])==5 and sum(e["target"] for e in r["events"])==1
    assert r["synaptic_ticks"]==128 and r["neuron_steps"]==5
    assert r["native_reconstruction_error"]<2e-6
    assert r["native_reward_calls"]==1
    assert r["state"]["parallel"].numel()==r["state"]["cascade"].numel()
    assert not r["state"]["cascade"][:,~r["mask"]].count_nonzero()


def test_relative_calibration_downweights_large_training_events():
    small=torch.tensor([1.,-1.],dtype=torch.float64)
    large=100*small
    examples=[(8,small[None],small),(8,large[None],-large)]
    plain=fit_age_readout(examples)
    robust=fit_age_readout(examples,relative_weighting=True)
    assert plain.coeffs[0,0]<-.95 and abs(float(robust.coeffs[0,0]))<1e-12
