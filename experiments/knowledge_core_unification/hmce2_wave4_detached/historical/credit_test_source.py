"""Mechanism invariants; native experiment is separately executed by runner."""
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[3])]
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile
from ziwago.core.spatiotemporal_credit import LocalCredit,bounded_delta,current_credit
from native_credit import Retention

@pytest.fixture
def profile():
    return BranchProfile("1"*64,"2"*64,(.8,.7,.5,-.4,.6,.7,.9),(True,)*7)

@pytest.fixture
def owners():
    return object(),SimpleNamespace(k=7),SimpleNamespace(k=7)

def policy(profile,owners,mode="causal",grant=True,pos=0,closure=False,prototypes=None):
    loop,*trees=owners
    return LocalCredit(loop,trees,mode=mode,grant=grant,profile=profile,position=pos,
        closure=closure,prototypes={} if prototypes is None else prototypes,report=[])

def frame(t,src):
    return SimpleNamespace(tick_id=t,mesh_final_source=torch.tensor([src]))

def test_bounded_support():
    delta=torch.tensor([[1.,-2.,0.],[3.,0.,4.]])
    support=torch.tensor([[True,False,True],[True,True,False]])
    got=bounded_delta(delta,torch.ones_like(delta)*10,support)
    assert got.norm()<=delta.norm()+1e-6
    assert (got[~support]==0).all()
    assert ((got*delta)>=0).all()
    assert (got.abs()<=1.5*delta.abs()+1e-6).all()

def test_owner_scope_and_nested_exception(profile,owners):
    p=policy(profile,owners);q=policy(profile,owners,"sham")
    assert current_credit(owners[0]) is None
    with p.activate():
        assert current_credit(owners[0]) is p
        assert current_credit(owners[1]) is p
        assert current_credit(object()) is None
        with pytest.raises(RuntimeError):
            with q.activate():
                assert current_credit(owners[2]) is q
                raise RuntimeError()
        assert current_credit(owners[2]) is p
    assert current_credit(owners[0]) is None

def test_mask_and_order(profile,owners):
    p=policy(profile,owners)
    out=SimpleNamespace(_credit_used=True)
    p.bind(out)
    delta=torch.arange(1.,13.).reshape(3,4)
    frames=[frame(1,[0,-1,-2,1]),frame(2,[-2,-1,-1,-2]),frame(3,[0,0,-1,-2])]
    got=p.population(out,frames,delta)
    support=torch.stack([(f.mesh_final_source>=0).any(0) for f in frames])
    assert (got[~support]==0).all() and got.norm()<=delta.norm()
    assert p.report[-1]["event_ticks"]==2
    with pytest.raises(ValueError):p.population(out,frames[::-1],delta)
    with pytest.raises(ValueError):p.population(object(),frames,delta)
    with pytest.raises(ValueError):p.bind(out)

def test_unconsumed(profile,owners):
    with pytest.raises(ValueError):policy(profile,owners).bind(SimpleNamespace(_credit_used=False))

@pytest.mark.parametrize("mode,grant",[("stock",True),("causal",False),("sham",False)])
def test_fallback_exact(profile,owners,mode,grant):
    p=policy(profile,owners,mode,grant)
    out=SimpleNamespace(_credit_used=True);p.bind(out)
    v=torch.randn(3,4)
    assert p.population(out,[],v) is v
    assert p.readout(v[0]) is not None
    assert torch.equal(p.readout(v[0]),v[0])
    assert not p.report and not p.prototypes

def test_sham_phase_differs(profile,owners):
    frames=[frame(1,[0,1]),frame(2,[1,0]),frame(3,[0,1])]
    out=SimpleNamespace(_credit_used=True)
    p=policy(profile,owners);s=policy(profile,owners,"sham")
    p.bind(out);s.bind(out)
    v=torch.ones(3,2)
    a=p.population(out,frames,v);b=s.population(out,frames,v)
    assert not torch.equal(a,b)
    assert a.norm()<=v.norm()+1e-6 and b.norm()<=v.norm()+1e-6

def test_physical_basal_contact(profile,owners):
    p=policy(profile,owners)
    p.bind(SimpleNamespace(_credit_used=True))
    d=torch.ones(7,14);mask=torch.arange(14)[None,:]//2==torch.arange(7)[:,None]
    x=torch.ones(1,14);x[:,0]=0
    a=torch.ones(1,3,7);a[:,:,1]=0
    o=torch.zeros_like(a)
    got=p.basal(owners[1],d,x,mask,(a,o))
    assert got[:,0].count_nonzero()==0 and got[1].count_nonzero()==0
    assert (got[~mask]==0).all() and got.norm()<=d.norm()
    assert p.report[-1]["eligible"]==11

def test_apical_historical_plateau(profile,owners):
    p=policy(profile,owners,pos=2,closure=True)
    p.bind(SimpleNamespace(_credit_used=True))
    delta=torch.ones(5,7);on=torch.zeros(1,5,7);on[:,2,6]=1
    got=p.apical(owners[1],delta,on)
    assert got.count_nonzero()==1 and got[2,6]>0
    assert p.report[-1]["phase"]=="closure"
    assert p.apical(owners[1],delta,None) is delta

def test_past_phase_overlap_only(profile,owners):
    past={0:torch.tensor([1.,0.])}
    p=policy(profile,owners,pos=1,prototypes=past)
    p.bind(SimpleNamespace(_credit_used=True))
    before=torch.tensor([1.,1.])
    after=p.readout(before)
    assert torch.equal(after,torch.tensor([.5,1.]))
    assert torch.equal(before,torch.tensor([1.,1.]))
    assert torch.equal(past[0],torch.tensor([1.,0.]))
    assert torch.equal(past[1],before)
    assert after.norm()<before.norm()

def test_d7_owner_source_model_revoke(profile,owners):
    trees=tuple(owners[1:])
    ledger=Retention(trees)
    make=lambda pr=profile,grant=True,tree=trees:BranchBinding(tree,pr,mode="typed",grant=grant)
    first=make();assert not ledger.recall(first)
    assert not ledger.commit(first,{0:0.})
    assert ledger.commit(first,{0:.8,1:.3})
    second=make();assert ledger.recall(second);assert second.trace=={0:.5,1:.3}
    assert not ledger.recall(make(grant=False))
    assert not ledger.recall(make(tree=tuple(reversed(trees))))
    stale=BranchProfile("3"*64,profile.model_pin,profile.scores,profile.known)
    assert not ledger.recall(make(stale))
    stale=BranchProfile(profile.source_pin,"4"*64,profile.scores,profile.known)
    assert not ledger.recall(make(stale))
    assert not Retention(trees).recall(make())
