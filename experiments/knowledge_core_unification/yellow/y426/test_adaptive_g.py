import dataclasses
import numpy as np
import pytest
from .adaptive_g import Controller, Trial, Observation, pin_h, sign_observation

KEY=b'external-test-observer-key-for-synthetic-fixtures'

def controller(*args,**kwargs): return Controller(*args,study_id='test-study',observer_key=KEY,**kwargs)


def fixture(c,h,pair='p',owner='a',sham='b',atp=.8,ado=.2,good=0,bad=1,tick=0):
    p=Trial(owner,'source','r1','context',pair,'snap','stim',tick,8,atp,ado,pin_h(h))
    q=dataclasses.replace(p,owner=sham)
    c.register_pair(p,q)
    a=c.plan(h,p,budget=2,forced=(good,)); b=c.plan(h,q,budget=2,mode='sham',forced=(bad,))
    def obs(p,u):
        n=tuple(4 if i in p.zones else 0 for i in range(len(c.costs)))
        t=p.trial
        return sign_observation(Observation(p.pin,t.owner,t.pair,t.start,t.start+t.ticks,1.,sum(n),n,.6,.4,u,t.source,t.revision,t.context,'observation-pin'),KEY)
    oa,ob=obs(a,.85),obs(b,.15)
    return a,oa,b,ob,{(oa.owner,oa.physical_event_id):oa,(ob.owner,ob.physical_event_id):ob}


def test_chemistry_and_h_separated():
    h=np.array([1.,2.,3.],dtype=np.float32); orig=pin_h(h)
    c=controller(3,[1.,1.,1.5]); a,oa,b,ob,ledger=fixture(c,h)
    state=c.state; trial=dataclasses.replace(a.trial,owner='fresh',atp=.1,ado=.9)
    c.plan(h,trial); c.plan(h,trial,mode='chemical_frozen')
    assert np.array_equal(c.state,state) and pin_h(h)==orig
    c.update_pair(a,oa,b,ob,ledger)
    assert not np.array_equal(c.state,state) and pin_h(h)==orig
    trial=dataclasses.replace(trial,atp=1.,ado=0.)
    r=c.plan(h,trial); assert r.zones==(0,) and r.status=='selected'
    assert c.plan(h,trial,mode='frozen').status=='ambiguous'
    assert c.plan(h,trial,budget=.5).status=='budget_refusal'


@pytest.mark.parametrize('which', ['dose','source','stale','spikes','zone_spikes','utility','missing','end','owner','revision','evidence_pin'])
def test_reject_invalid_atomic(which):
    h=np.array([1.,2.,3.]); c=controller(3,[1.,1.]);a,oa,b,ob,ledger=fixture(c,h)
    bad={'dose':2.,'source':'wrong','stale':None,'spikes':0,'zone_spikes':(4,0),'utility':float('nan'),'missing':None,'end':9,'owner':'wrong','revision':'wrong','evidence_pin':''}
    if which=='stale': c.update_pair(a,oa,b,ob,ledger)
    elif which=='missing': ledger={}
    else:
        ob=dataclasses.replace(ob,**{which:bad[which]});
        if which!='utility': ob=sign_observation(ob,KEY)
        ledger[(ob.owner,ob.physical_event_id)]=ob
    s=c.state; gen=c.generation
    with pytest.raises(ValueError):c.update_pair(a,oa,b,ob,ledger)
    assert np.array_equal(s,c.state) and gen==c.generation


def test_cost_mismatch():
    c=controller(3,[1.,2.]);h=np.ones(3);a,oa,b,ob,l=fixture(c,h)
    with pytest.raises(ValueError): c.update_pair(a,oa,b,ob,l)


def test_recurrent_history_and_clock():
    c=controller(3,[1.,1.]); h=np.ones(3); a,oa,b,ob,l=fixture(c,h);c.update_pair(a,oa,b,ob,l)
    with pytest.raises(ValueError): c.plan(h,a.trial)
    x=c.plan(h,dataclasses.replace(a.trial,start=8));y=c.plan(h,dataclasses.replace(b.trial,start=8));assert x.feature!=y.feature
    assert c.generation==1


def test_equal_reward_no_learning_and_held_synthetic():
    c=controller(2,[1.,1.]); h=np.array([1.,0.]); a,oa,b,ob,l=fixture(c,h)
    ob=sign_observation(dataclasses.replace(ob,utility=oa.utility),KEY);l[(ob.owner,ob.physical_event_id)]=ob
    c.update_pair(a,oa,b,ob,l);assert not np.any(c.state)
    # Independent held fixtures; source tasks constructed in NumPy, not native efficacy.
    for i,sign in enumerate([1.,-1.]*12):
        x=np.array([sign,0.]);a,oa,b,ob,l=fixture(c,x,pair=f'fit-{i}',owner=f'a{i}',sham=f'b{i}',good=int(sign<0),bad=int(sign>0));c.update_pair(a,oa,b,ob,l)
    for i,sign in enumerate([1.,-1.]*10):
        x=np.array([sign,.15]); t=Trial(f'held{i}','held','r1','ctx',f'h{i}','snap','stim',0,8,1.,0.,pin_h(x))
        assert c.plan(x,t).zones==(int(sign<0),)
        assert c.plan(x,t,mode='frozen').status=='ambiguous'
        assert c.plan(x,t,mode='sham').zones==(int(sign>0),)


def test_fork_verified_recurrent_history_for_next_matched_pair():
    c=controller(2,[1.,1.]);h=np.ones(2);a,oa,b,ob,l=fixture(c,h);c.update_pair(a,oa,b,ob,l)
    with pytest.raises(ValueError):c.fork_history('a',('c','d'),parent_event=('a','wrong'),clone_snapshot='snap')
    c.fork_history('a',('c','d'),parent_event=('a','p'),clone_snapshot='snap')
    a,oa,b,ob,l=fixture(c,h,pair='next',owner='c',sham='d',tick=8)
    assert a.feature==b.feature and a.feature[-2]>0 and a.feature[-1]==0
    c.update_pair(a,oa,b,ob,l); assert c.generation==2


def test_forged_signature_foreign_controller_and_capacity():
    c=controller(2,[1.,1.],capacity=8); h=np.ones(2);a,oa,b,ob,l=fixture(c,h)
    forged=dataclasses.replace(oa,utility=.95);l[(oa.owner,oa.physical_event_id)]=forged
    with pytest.raises(ValueError):c.update_pair(a,forged,b,ob,l)
    other=Controller(2,[1.,1.],study_id='foreign',observer_key=KEY)
    with pytest.raises(ValueError):other.update_pair(a,oa,b,ob,l)
    assert not np.any(c.state)
    for i in range(6): c.plan(h,dataclasses.replace(a.trial,owner=f'eval{i}'))
    with pytest.raises(ValueError): c.plan(h,dataclasses.replace(a.trial,owner='overflow'))
    l[(oa.owner,oa.physical_event_id)]=oa
    c.update_pair(a,oa,b,ob,l)
    c.plan(h,dataclasses.replace(a.trial,owner='new-eval'))


def test_fitted_fixed_policy_and_chemistry_frozen():
    c=controller(2,[1.,1.]);h=np.ones(2);a,oa,b,ob,l=fixture(c,h);c.update_pair(a,oa,b,ob,l)
    t=dataclasses.replace(a.trial,owner='eval')
    assert c.plan(h,t,mode='fixed').zones==c.plan(h,t).zones
    assert c.plan(h,t,mode='chemical_frozen').zones==c.plan(h,t).zones
    state=c.state; c.plan(h,dataclasses.replace(t,atp=.1,ado=.9));assert np.array_equal(state,c.state)
