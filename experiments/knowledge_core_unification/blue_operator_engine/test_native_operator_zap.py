"""One-page ZAP residual selection, actual observed recurrence, delayed reward."""
import numpy as np
import torch
from .native_operator_zap import NativeZAPProvider,ACTIONS,options,replace_one
from .native_operator_bank import PLANS,OperatorKernel,KernelReader
from .selector import Plan,OperatorSelector
from .engine import Cost
from ..blue_zone_activation.geometry import Geometry

class Gate:
    def route(self,frame,k,energy,ado):
        return np.array([0,2,4]),np.array([.5,.3,.2])

class Reader:
    nbytes=8244
    gate=Gate()
    def read_selected(self,f,idx,g):
        r=np.zeros((8,3))
        for i,w in zip(idx,g):r[int(i),0]=w
        return r,idx,g,Cost(memory_macs=1096)

def test_replace_one_same_K_weights_and_no_illegal_pages():
    idx=np.array([0,2,4]);g=np.array([.5,.3,.2])
    opts=options(idx);assert 'page0'not in opts and 'keep'in opts and len(opts)==6
    new,weights=replace_one(idx,g,'page7')
    np.testing.assert_array_equal(new,[0,2,7]);np.testing.assert_array_equal(weights,g)
    np.testing.assert_array_equal(idx,[0,2,4])
    try:replace_one(idx,g,'page2')
    except RuntimeError:pass
    else:raise AssertionError('duplicate/ineligible page accepted')

def make(arm,seed=93):
    rng=np.random.default_rng(seed);geo=Geometry(seed+1)
    f=geo.frame(rng.normal(size=(3,64)),'factorized')
    sel=OperatorSelector([Plan(p,1.)for p in ACTIONS],input_dim=64,context_dim=6,sketch_dim=16,seed=seed+2,max_pending=32)
    algebra=OperatorSelector([Plan(p,1.)for p in PLANS],input_dim=64,context_dim=1,sketch_dim=16,seed=seed+3)
    p=NativeZAPProvider({n:Reader()for n in PLANS},{},sel,arm,'original',OperatorKernel(geo,seed+4),eos_id=2,algebra_selector=algebra)
    return p,f

def test_observed_previous_physical_context_requires_actual_causal_order():
    p,f=make('zap_recurrent');q,_=make('zap_phase_only')
    p.training=True;q.training=True;p.start_query();q.start_query()
    assert p.read(f,.7,.2,0)[1]['physical_context']==q.read(f,.7,.2,0)[1]['physical_context']
    for z in (p,q):
        z.finish_physical(eventful=True,feature_norm=2.,mesh_winners=5,zonal_spikes=256,position=0)
        z.finish(torch.tensor([0.,1.,0.]),True);z.observe(1,{'predicted_before_update':1})
    c=p.read(f,.6,.3,1)[1]['physical_context'];blank=q.read(f,.6,.3,1)[1]['physical_context']
    assert c[0]==0 and c[1]==1 and c[2]==1 and c[3]==2/3 and c[4]>0 and c[5]>0
    assert blank==[0.,0.,0.,0.,0.,0.]
    assert p.nbytes==q.nbytes

def test_delayed_actual_sequence_feedback_and_held_freeze():
    p,f=make('zap_recurrent',101);s=p.selector;p.training=True;p.start_query()
    h=f.digest
    for pos,target in enumerate((1,2)):
        res,meta=p.read(f,.9,.1,pos);assert meta['zap_action']in meta['eligible_actions'] and f.digest==h
        assert sorted(meta['pages'])!=[] and len(meta['pages'])==3 and meta['g']==meta['source_g']
        p.finish_physical(eventful=True,feature_norm=1.,mesh_winners=2,zonal_spikes=12,position=pos)
        scores=torch.zeros(3);scores[target]=1
        p.finish(scores,True);p.observe(target,{'predicted_before_update':target})
        if pos==0:assert sum(s.summary()['counts'].values())==0
    assert sum(s.summary()['counts'].values())==2 and all(r['success']==1 for r in p.feedback)
    assert p.sequence_feedback==[{'success':1.,'n_tokens':2}]
    p.begin_eval();state=s.summary()
    p.start_query();p.read(f,.5,.5,0)
    p.finish_physical(eventful=False,feature_norm=0.,mesh_winners=0,zonal_spikes=0,position=0)
    m=p.read(f,.3,.9,1)[1];assert m['physical_context'][1]==1 and m['physical_context'][2]==0
    p.finish(torch.tensor([0.,1.,0.]),False);p.observe(1)
    assert s.summary()==state and p.report()['selector_frozen_during_held']

def test_incomplete_sequence_abandons_all_page_receipts_and_reader_selected_parity():
    p,f=make('zap_phase_only',110);p.training=True;p.start_query();p.read(f,1.,0.,0)
    p.finish(torch.tensor([0.,1.,0.]),True);p.observe(1,{'predicted_before_update':1})
    p.start_query()
    assert sum(p.selector.summary()['counts'].values())==0 and p.selector.summary()['pending']==0 and p.abandoned==1
    rng=np.random.default_rng(111);geo=Geometry(112);k=OperatorKernel(geo,113);r=KernelReader(k,'hybrid',rng.normal(size=(8,64,3)),rng.normal(size=(65,8)))
    frame=geo.frame(rng.normal(size=(3,64)),'factorized');a=r.read(frame,.6,.3);b=r.read_selected(frame,a[1],a[2])
    np.testing.assert_array_equal(a[0],b[0]);assert a[3]==b[3]
