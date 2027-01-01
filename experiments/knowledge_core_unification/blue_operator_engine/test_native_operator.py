"""Contract tests for the disposable native transport and selector adapter."""
import numpy as np
import torch
from types import SimpleNamespace
from .native_operator import combine,scoped,PilotProvider,GAIN
from .native_operator_bank import OperatorKernel,KernelReader,NativeBankProvider,PLANS,build
from .selector import OperatorSelector,Plan
from ..blue_zone_activation.geometry import Geometry

def test_transport_exact_angle_and_zero_abstention():
    rng=np.random.default_rng(42);x=rng.normal(size=64);z=rng.normal(size=64)
    y,ok=combine(x,z)
    assert ok
    np.testing.assert_allclose(np.linalg.norm(y),np.linalg.norm(x),atol=1e-12)
    np.testing.assert_allclose(y@x/np.linalg.norm(y)/np.linalg.norm(x),np.sqrt(1-GAIN**2),atol=1e-12)
    y,ok=combine(x,np.zeros(64));assert not ok and np.array_equal(y,x)
    y,ok=combine(x,x);assert not ok and np.array_equal(y,x)

def test_all_operator_features_same_width_and_immutable_source():
    rng=np.random.default_rng(43);g=Geometry(44);kernel=OperatorKernel(g,45)
    f=g.frame(rng.normal(size=(3,64)),'factorized');pin=f.digest
    for p in PLANS:
        for i in range(8):
            x,cost=kernel.feature(f,i,p)
            assert x.shape==(64,) and np.isfinite(x).all()
            assert f.digest==pin
            assert cost.counted>=0
    assert not np.array_equal(kernel.feature(f,3,'tensor')[0],kernel.feature(f,3,'hybrid')[0])
    assert not np.array_equal(kernel.feature(f,7,'phasor')[0],kernel.feature(f,7,'original')[0])

class FakeReader:
    nbytes=8244
    def read(self,f,atp,ado):
        z=np.arange(24,dtype=float).reshape(8,3)+1
        return z,np.array([0,1,2]),np.array([.3,.3,.4]),__import__('experiments.knowledge_core_unification.blue_operator_engine.engine',fromlist=['Cost']).Cost(memory_macs=576)

def test_native_selector_is_post_observation_only():
    rng=np.random.default_rng(46);g=Geometry(47);f=g.frame(rng.normal(size=(3,64)),'factorized')
    sel=OperatorSelector([Plan(p,1.) for p in PLANS],input_dim=64,context_dim=1,seed=48,sketch_dim=16)
    p=NativeBankProvider({n:FakeReader()for n in PLANS},{},sel,'adaptive','original',OperatorKernel(g,49))
    p.training=True
    p.read(f,.7,.2,0)
    assert sum(sel.summary()['counts'].values())==0
    p.finish(torch.tensor([0.,1.,0.]),True)
    p.observe(1)
    assert sum(sel.summary()['counts'].values())==1
    assert p.feedback[-1]['success']==1
    p.read(f,.7,.2,1);p.finish(torch.tensor([0.,1.,0.]),False);p.observe(1)
    assert p.feedback[-1]['success']==0
    p.begin_eval()
    s=sel.summary()
    p.read(f,.4,.7,1);p.finish(torch.tensor([0.,1.,0.]),True)
    p.observe(1)
    assert sel.summary()==s and p.report()['selector_frozen_during_held']

def test_route_hook_only_token_component_preserves_ca3_motor_and_no_logit_mask():
    rng=np.random.default_rng(50);g=Geometry(51);f=g.frame(rng.normal(size=(3,64)),'factorized')
    baseline=torch.from_numpy(rng.normal(size=64).astype(np.float32))
    class R:
        def clean_up_stimulus_in_ca3_attractor(self,q):return q.clone(),[]
    class S:
        last_spike_nonzero=True
        def learn(self,*a):return {}
    class C:
        def __init__(self):
            self.chemistry=SimpleNamespace(tick=0,zone_atp=torch.ones(2),zone_ado=torch.zeros(2))
            self.dendritic_plateau_readout=R();self.spiking_language_loop=S()
            self.last_selected_ca3_pole_indices=[];self.actual=[]
        def _prepare_language_query(self,prompt):
            out,_=self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(baseline)
            self._single_tick_cortical_step(out)
            self._single_tick_cortical_step(torch.roll(out,1))
            return out,[out],None
        def _transmit_temporal_vector(self,x):return x
        def _single_tick_cortical_step(self,x):self.chemistry.tick+=1;self.actual.append(x.clone())
        def _present_language_window(self,x):
            self.actual.append(x.clone());self.chemistry.tick+=1
            return SimpleNamespace(zone_event_frames=[])
        def _language_token_components(self,q,prefix,pos):
            x=self._transmit_temporal_vector(q.clone());out=self._present_language_window(x)
            return {'mesh_decoder':torch.arange(50257)},out,None,None
    c=C();orig=C._transmit_temporal_vector
    class Rdr:
        nbytes=1
        def read(self,frame,k,**kw):
            return np.arange(24).reshape(8,3)+1,[0,1,2],np.array([.3,.3,.4])
    class P:
        nbytes=1;training=False
        def read(self,frame,atp,ado,pos):
            return np.arange(24).reshape(8,3)+1,{}
        def finish(self,*a):pass
        def observe(self,*a):pass
    basis=np.linalg.qr(rng.normal(size=(64,24)))[0].T
    log=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
    with scoped(c,P(),{'p':f},basis,'post',log,timing,np.eye(64)):
        q,_,_=c._prepare_language_query('p')
        assert torch.equal(c.actual[0],baseline) and torch.equal(c.actual[1],torch.roll(baseline,1))
        result=c._language_token_components(q,[],0)
        assert not torch.equal(c.actual[-1],baseline)
        assert len(result[0]['mesh_decoder'])==50257
    assert C._transmit_temporal_vector is orig
    assert sum(timing['physical_ticks'])==3

def test_sequence_selector_observes_only_after_actual_eos():
    from .native_operator_bank import SequenceNativeBankProvider
    rng=np.random.default_rng(52);g=Geometry(53);f=g.frame(rng.normal(size=(3,64)),'factorized')
    sel=OperatorSelector([Plan(p,1.) for p in PLANS],input_dim=64,context_dim=1,seed=54,sketch_dim=16)
    p=SequenceNativeBankProvider({n:FakeReader()for n in PLANS},{},sel,'adaptive_seq','original',OperatorKernel(g,55),eos_id=2)
    p.training=True;p.start_query()
    first=p.read(f,.7,.2,0)[1]['plan'];p.finish(torch.tensor([0.,1.,0.]),True);p.observe(1,{'predicted_before_update':1})
    assert sum(sel.summary()['counts'].values())==0
    second=p.read(f,.2,.9,1)[1]['plan'];assert first==second
    p.finish(torch.tensor([0.,0.,1.]),True);p.observe(2,{'predicted_before_update':2})
    assert sum(sel.summary()['counts'].values())==1 and p.feedback[-1]['success']==1
    assert p.feedback[-1]['n_tokens']==2
    p.begin_eval();s=sel.summary()
    p.start_query();first=p.read(f,.6,.4,0)[1]['plan']
    second=p.read(f,.1,.9,1)[1]['plan'];assert first==second
    assert sel.summary()==s and p.report()['selector_frozen_during_held']

def test_prepared_bridge_resonance_parity():
    rng=np.random.default_rng(56);g=Geometry(57);k=OperatorKernel(g,58)
    fs=[g.frame(rng.normal(size=(3,64)),'factorized') for _ in range(10)]
    for p in ('tensor','hybrid'):
        w=rng.normal(size=(8,64,3));gate=rng.normal(size=(65,8))
        r=KernelReader(k,p,w,gate)
        for f in fs:
            a=r.read(f,.3,.7,prepared=False);b=r.read(f,.3,.7,prepared=True)
            np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
            np.testing.assert_allclose(a[0],b[0],atol=2e-14,rtol=0)

def test_sequence_partial_training_receipt_abandoned_not_rewarded():
    from .native_operator_bank import SequenceNativeBankProvider
    rng=np.random.default_rng(59);g=Geometry(60);f=g.frame(rng.normal(size=(3,64)),'factorized')
    sel=OperatorSelector([Plan(p,1.) for p in PLANS],input_dim=64,context_dim=1,seed=61,sketch_dim=16)
    p=SequenceNativeBankProvider({n:FakeReader()for n in PLANS},{},sel,'adaptive_seq','original',OperatorKernel(g,62),eos_id=2)
    p.training=True;p.start_query();p.read(f,.7,.2,0)
    p.finish(torch.tensor([0.,1.,0.]),True);p.observe(1,{'predicted_before_update':1})
    p.start_query() # no real EOS teaching observation
    assert sum(sel.summary()['counts'].values())==0 and sel.summary()['pending']==0
    assert p.abandoned==1 and not p.feedback

def test_work_cap_and_optional_prior_validation():
    from .native_operator_bank import DECLARED_WORK_CAP
    from .native_operator_latency import read_cost_prior
    from pathlib import Path
    rng=np.random.default_rng(64);g=Geometry(65);k=OperatorKernel(g,66)
    fs=[g.frame(rng.normal(size=(3,64)),'factorized') for _ in range(50)]
    for p in PLANS:
        r=KernelReader(k,p,rng.normal(size=(8,64,3)),rng.normal(size=(65,8)))
        for f in fs:
            _,_,_,c=r.read(f,.3,.7)
            assert c.counted<=DECLARED_WORK_CAP
    prior=read_cost_prior(Path(__file__).parent/'native_evidence_latency_calibration.json')
    assert set(prior)==set(PLANS) and max(prior.values())==1.0

def test_histogram_sham_maximal_derangement_of_observed_plans():
    from .native_operator import matched_plan_shuffle
    from collections import Counter
    for plans in [['original']*5,['original']*3+['tensor']*2,['original']*5+['tensor']*2+['phasor']*2,['original']*2+['tensor']*2+['phasor']*2]:
        reads=[dict(kind='post_read',pos=0,frame=str(i),plan=p)for i,p in enumerate(plans)]
        original,new,changed=matched_plan_shuffle(reads)
        if len(set(plans))==1:assert not new and changed==0
        else:assert Counter(new.values())==Counter(original.values()) and changed==min(len(plans),2*(len(plans)-max(Counter(plans).values())))

def test_stable_plan_per_token_feedback_factorial_control():
    from .native_operator_bank import StableTokenNativeBankProvider
    rng=np.random.default_rng(67);g=Geometry(68);f=g.frame(rng.normal(size=(3,64)),'factorized')
    sel=OperatorSelector([Plan(p,1.) for p in PLANS],input_dim=64,context_dim=1,seed=69,sketch_dim=16)
    p=StableTokenNativeBankProvider({n:FakeReader()for n in PLANS},{},sel,'stable_token','original',OperatorKernel(g,70))
    p.training=True;p.start_query();first=p.read(f,.7,.2,0)[1]['plan']
    p.finish(torch.tensor([0.,1.,0.]),True);p.observe(1,{'predicted_before_update':1})
    assert sum(sel.summary()['counts'].values())==1
    second=p.read(f,.2,.9,1)[1]['plan'];assert first==second
    p.finish(torch.tensor([0.,0.,1.]),True);p.observe(2,{'predicted_before_update':2})
    assert sum(sel.summary()['counts'].values())==2
    p.begin_eval();s=sel.summary()
    p.start_query();first=p.read(f,.6,.4,0)[1]['plan'];second=p.read(f,.1,.9,1)[1]['plan']
    assert first==second and sel.summary()==s and p.report()['selector_frozen_during_held']
