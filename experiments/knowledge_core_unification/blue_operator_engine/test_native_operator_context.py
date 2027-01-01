"""Frozen context baseline and conservative native adapter contracts."""
import numpy as np
import torch
from .native_operator_context import (ContextStaticModel,GlobalBudgetProvider,UCBSequenceBudgetProvider,
    ConservativeContextSequenceProvider)
from .native_operator_bank import PLANS,OperatorKernel
from .selector import Plan,OperatorSelector
from .conservative_selector import BaselineBackedSelector
from .engine import Cost
from ..blue_zone_activation.geometry import Geometry,Frame,unit

class Reader:
    nbytes=8244
    def __init__(self,index):self.index=index
    def read(self,f,atp=1.,ado=0.):
        z=np.zeros((8,3));z[0,self.index%3]=1
        return z,np.array([0,1,2]),np.array([.3,.3,.4]),Cost(memory_macs=576)

def test_frozen_source_context_model_unknown_context_fallback():
    rng=np.random.default_rng(80);geo=Geometry(81);known=unit(rng.normal(size=16))/np.sqrt(3)
    fs=[Frame(np.r_[unit(rng.normal(size=24))/np.sqrt(3),unit(rng.normal(size=24))/np.sqrt(3),known],'factorized')for _ in range(12)]
    readers={p:Reader(i)for i,p in enumerate(PLANS)}
    model=ContextStaticModel.fit(readers,fs,np.arange(len(fs))%3,'original',{p:1. for p in PLANS})
    pin=model.pin
    other=rng.normal(size=16);other=unit(other-other@unit(known)*unit(known))/np.sqrt(3)
    held=Frame(np.r_[fs[0].h[:48],other],'factorized')
    plan,meta=model.choose(held)
    assert plan=='original' and meta['reason']=='unseen_context_fallback'
    assert model.pin==pin and model.weights.flags.writeable is False
    for f in fs:assert model.choose(f)[0] in PLANS and model.pin==pin

def test_conservative_context_sequence_and_installed_budget_equal():
    rng=np.random.default_rng(82);geo=Geometry(83);known=unit(rng.normal(size=16))/np.sqrt(3)
    fs=[Frame(np.r_[unit(rng.normal(size=24))/np.sqrt(3),unit(rng.normal(size=24))/np.sqrt(3),known],'factorized')for _ in range(12)]
    readers={p:Reader(i)for i,p in enumerate(PLANS)}
    model=ContextStaticModel.fit(readers,fs,np.arange(len(fs))%3,'original',{p:1. for p in PLANS})
    held=Frame(np.r_[unit(rng.normal(size=24))/np.sqrt(3),unit(rng.normal(size=24))/np.sqrt(3),known],'factorized')
    plans=[Plan(p,1.)for p in PLANS]
    ucb=OperatorSelector(plans,input_dim=64,context_dim=1,sketch_dim=16,seed=84)
    con=BaselineBackedSelector(plans,input_dim=64,context_dim=16,seed=84)
    kernel=OperatorKernel(geo,85)
    a=GlobalBudgetProvider(readers,{},ucb,'strong_fixed','original',kernel)
    a.install_context_budget(model,ucb,con)
    b=UCBSequenceBudgetProvider(readers,{},ucb,'ucb_sequence','original',kernel,eos_id=2)
    b.install_context_budget(model,ucb,con)
    c=ConservativeContextSequenceProvider(readers,{},con,'context_conservative','original',kernel,eos_id=2)
    c.install_context_budget(model,ucb,con)
    assert a.nbytes==b.nbytes==c.nbytes
    c.training=True;c.start_query();q=c.read(held,.8,.2,0)[1]
    c.finish(torch.tensor([0.,1.,0.]),True);c.observe(1,{'predicted_before_update':1})
    assert sum(con.summary()['observation_counts'].values())==0
    q2=c.read(held,.3,.7,1)[1];assert q['plan']==q2['plan']
    c.finish(torch.tensor([0.,0.,1.]),True);c.observe(2,{'predicted_before_update':2})
    assert sum(con.summary()['observation_counts'].values())==1 and c.feedback[0]['success']==1
    c.begin_eval();s=con.summary();pin=model.pin
    c.start_query();q=c.read(held,.7,.3,0)[1];q2=c.read(held,.1,.9,1)[1]
    assert q['plan']==q2['plan'] and con.summary()==s and model.pin==pin
    assert c.report()['selector_frozen_during_held'] and c.report()['context_model_pin']==pin

def test_context_factory_reserved_CAL_ids_and_frozen_B_selector():
    from .native_operator_context import make_context_provider,NATIVE_OBJECTS,CAL_OBJECTS
    import itertools
    seed=12189;rng=np.random.default_rng(seed+3091)
    a=rng.permutation(np.tile(np.arange(3),4));b=rng.permutation(np.tile(np.arange(3),2));c=rng.permutation(np.array([0,1,2,0]))
    rows=[];g=Geometry(seed+12150);vectors=unit(np.random.default_rng(86).normal(size=(22,64)))
    for ctx in range(4):
        pairs=list(itertools.product(range(12),range(6)))
        for j,k in enumerate(rng.permutation(len(pairs))):
            o,r=pairs[k];y=int((a[o]+c[ctx])%3 if ctx==0 else (b[r]+c[ctx])%3 if ctx==1 else (a[o]*b[r]+c[ctx])%3 if ctx==2 else (a[o]+b[r]+c[ctx])%3)
            rows.append(dict(key=(o,r,ctx),stage='A'if ctx<3 else 'B',split='fit'if j<42 else 'cal'if j<56 else 'held',y=y,
                roles=np.stack([vectors[o],vectors[12+r],vectors[18+ctx]])))
    fr={r['key']:g.frame(r['roles'],'factorized') for r in rows}
    x=make_context_provider('A','context_conservative',seed,g,rows,fr,None,50256)
    f=make_context_provider('A','global_fixed',seed,g,rows,fr,None,50256)
    assert x.nbytes==f.nbytes
    actual={fr[r['key']].digest for r in rows if r['stage']=='A' and r['split']=='cal' and r['key'][0]in CAL_OBJECTS}
    assert set(x.context_model.frame_digests)==actual
    assert not actual&{fr[r['key']].digest for r in rows if r['key'][0]in NATIVE_OBJECTS}
    y=make_context_provider('B','context_conservative',seed,g,rows,fr,x,50256)
    assert y.context_model is x.context_model and y.context_model.pin==x.context_model.pin
    assert y.context_selector is x.context_selector and y.base_ucb is x.base_ucb
