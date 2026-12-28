"""The DCC closure address is not permission to rejuvenate mature state.

Adapted from NightLab R09's explicit controller-only reopening witness.
This tests actual native DCC transitions, never a Flat owner or training claim.
"""
import pytest
import torch

from ziwago.cortex.dcc import DevelopmentalReadinessController


def ready():
    return dict(itpc=torch.ones(4),pred_accuracy=torch.ones(4),
                exc=torch.ones(4),inh=torch.ones(4),n_events=torch.full((4,),20.))


def bits(t):
    return t.detach().contiguous().view(torch.uint8).clone()


@pytest.mark.parametrize("old_age", [False, True])
def test_reopen_only_closure_not_maturity_or_effective_window(old_age):
    c=DevelopmentalReadinessController(4,window_w=1,min_plastic_fraction=.25)
    c.tick(ready(),dt=1000.)
    if old_age:
        c.tick(ready(),dt=20000.)
    assert c.closed.tolist()==[True,True,True,False]
    prior={name:bits(getattr(c,name)) for name in
           ("age","maturity","eta","g_inh","sigma_noise","readiness","closure_age")}
    eta=c.eta.clone()
    previously_available=c.effective_plasticity().clone()
    assert c.telemetry()["plastic_zones"]==1
    assert previously_available[:3].count_nonzero()==0
    assert c.reopen([2,0,1,1],reason="actual distribution shift")==3
    assert c.closed.tolist()==[False,False,False,False]
    assert c.consecutive_ready[:3].tolist()==[0,0,0]
    assert c.closure_reason[:3]==["reopened:actual distribution shift"]*3
    for name,value in prior.items():
        assert torch.equal(bits(getattr(c,name)),value),name
    # Nominal open slots != guaranteed positive learning. Reopening must
    # expose only the existing per-zone effective window, not modify eta.
    assert torch.equal(bits(c.effective_plasticity()),bits(eta))
    assert c.telemetry()["plastic_zones"]==4
    # Match the represented gain, not the age-specific value. Current-source
    # FP32 happens to round maturity to one at age21,000/tau1,000 and yields
    # zero gain. That is a separately measured observation, not an assertion:
    # a qualified future maturity/precision law may retain a positive tail.
    # Regardless, reopening must not fabricate or erase represented gain.
    assert c.effective_plasticity().count_nonzero()==eta.count_nonzero()


def test_reopen_mixed_invalid_address_is_atomic_even_after_valid_address():
    c=DevelopmentalReadinessController(4,window_w=1,min_plastic_fraction=.25)
    c.tick(ready(),dt=1000.)
    before={n:bits(v) for n,v in vars(c).items() if torch.is_tensor(v)}
    reasons=list(c.closure_reason)
    for indices in ([0,4], [1,True], [2,-1]):
        with pytest.raises((TypeError,ValueError)):
            c.reopen(indices,reason="mixed invalid fixture")
        assert c.closure_reason==reasons
        assert all(torch.equal(bits(getattr(c,n)),v) for n,v in before.items())
