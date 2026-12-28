from dataclasses import replace
import pytest,torch
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.delayed_credit import NativeDelayedWindow,smooth_sensitivity,smooth_bptt,_sha


def fixture(seed=1):
    syn=GenesisSynapse(4,4,USSynapseCfg(density=1.,eta=.02),seed=seed);syn.externally_clocked=True
    n=USNeuronPool(4,USNeuronCfg(stochastic=False,theta=-65.));n.reset_state(1)
    return syn,n


def prepared():
    s,n=fixture();window=NativeDelayedWindow(s,n);observation=window.observe(torch.tensor([[1.,0.,1.,0.]]));receipt=window.wait(5)
    return s,n,window,observation,receipt


def test_actual_native_event_then_delayed_signed_update_once():
    rows={}
    for da in (-1.,0.,1.):
        s,n,w,o,receipt=prepared();assert bool(o['error'].norm()) and bool(s.eligibility.norm())
        v=w.reward(receipt,da);rows[da]=v
        assert v['local_clock_ticks']==6 and v['native_teaching_calls']==1
        after=_sha(s)
        with pytest.raises(ValueError,match='consumed'):w.reward(receipt,da)
        assert _sha(s)==after
    elig=rows[0.]['eligibility'];assert ((rows[1.]['delta']-rows[0.]['delta'])*elig).sum()>0
    assert ((rows[-1.]['delta']-rows[0.]['delta'])*elig).sum()<0


def test_bound_receipt_refuses_other_owner_tamper_and_invalid_feedback():
    a,_,wa,_,ra=prepared();b,_,wb,_,rb=prepared();before=_sha(b)
    assert ra!=rb  # nonce binds two physically distinct same-state owners
    with pytest.raises(ValueError):wb.reward(ra,1.)
    with pytest.raises(ValueError):wb.reward(replace(rb,delay_ticks=8),1.)
    with pytest.raises(ValueError):wb.reward(rb,float('nan'))
    assert _sha(b)==before
    b.w_fast.add_(.01);modified=_sha(b)
    with pytest.raises(ValueError,match='stale'):wb.reward(rb,1.)
    assert _sha(b)==modified


def test_native_failed_reward_rolls_back_without_consuming_receipt(monkeypatch):
    s,n,w,_,r=prepared();before=_sha(s);learn=s.learn
    def fail(*a,**kw):
        learn(*a,**kw);raise RuntimeError('injected after native write')
    monkeypatch.setattr(s,'learn',fail)
    with pytest.raises(RuntimeError,match='injected'):w.reward(r,1.)
    assert _sha(s)==before and w.phase=='ready'
    monkeypatch.setattr(s,'learn',learn);assert w.reward(r,1.)['native_teaching_calls']==1


def test_smooth_full_trace_exact_and_local_block_on_disconnected_graph():
    g=torch.Generator().manual_seed(7);n=4;w=torch.rand((n,n),generator=g,dtype=torch.float64)*.1
    x=torch.randn(8,n,generator=g,dtype=torch.float64);b=torch.randn(n,generator=g,dtype=torch.float64)
    exact,loss=smooth_bptt(w,x,b,.4,leak=.4);full,l,bytes_full=smooth_sensitivity(w,x,b,.4,leak=.4,block_size=n)
    torch.testing.assert_close(exact,full,atol=1e-12,rtol=1e-12);assert abs(l-loss)<1e-12
    mask=(torch.arange(n)[:,None]//2)==(torch.arange(n)[None,:]//2);w=w*mask
    exact,_=smooth_bptt(w,x,b,.4,leak=.4);local,_,bytes_local=smooth_sensitivity(w,x,b,.4,leak=.4,block_size=2)
    torch.testing.assert_close(exact[mask],local[mask],atol=1e-12,rtol=1e-12);assert bytes_local*2==bytes_full
