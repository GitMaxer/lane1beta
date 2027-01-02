import json
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from .learned_operator import Scope,LearnedOperator,AdaptiveUtility,LearnedScoreCall,dispatch_learned


def ids(prefix,n):return [f'{prefix}:{i}' for i in range(n)]


def panel(seed,d,kind):
    rng=np.random.default_rng(seed);w=rng.normal(size=2*d);w*=.3/np.linalg.norm(w)
    u=np.linalg.qr(rng.normal(size=(d,2)))[0];v=np.linalg.qr(rng.normal(size=(d,2)))[0]
    B=(u*np.array([.8,.6]))@v.T if kind=='rank2' else np.zeros((d,d)) if kind=='additive' else np.linalg.qr(rng.normal(size=(d,d)))[0]/np.sqrt(d)
    def data(n,noise=True):
        x=rng.normal(size=(n,d));y=rng.normal(size=(n,d));z=np.c_[x,y]@w+np.sum((x@B)*y,axis=1)
        if noise:z+=rng.normal(scale=.05,size=n)
        return x,y,z
    fit=data(1024);cal=data(256);x,y,z=data(512,False);scope=Scope('source-'+str(seed),'chart',1,'score')
    op=LearnedOperator(scope,fit,cal,ids('fit',1024),ids('cal',256),seed=seed+1)
    scores=op.score(scope,x,y,budget=100_000_000,held_ids=ids('held',512));assert scores.status=='candidate_only',scores
    p=np.asarray(scores.values);shift=np.c_[x,y]@w+np.sum((x@np.roll(B,1,axis=1))*y,axis=1)
    top=lambda a,b:int((a.reshape(-1,8).argmax(1)==b.reshape(-1,8).argmax(1)).sum())
    result={'seed':seed,'d':d,'kind':kind,'selected':scores.family,'top1':top(p,z),'linear_top1':top(op._linear.predict(x,y),z),'fixed_top1':top(op._fixed.predict(x,y),z),'rank_top1':top(op._learned.predict(x,y),z),'sketch_top1':top(op._sketch.predict(x,y),z),'sketch_bytes':op.receipt['sketch_payload_bytes'],'hidden_shift_top1':top(p,shift),'payload_bytes':op.receipt['payload_bytes'],'fixed_bytes':op.receipt['baseline_payload_bytes'],'resident_model_payload_bytes':op.receipt['model_payload_bytes'],'envelope_bytes':op.receipt['envelope_bytes'],'id_bytes':op.receipt['group_id_utf8_bytes']}
    return op,scope,x,y,result


class LearnedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.op,cls.scope,cls.x,cls.y,cls.panel=panel(20271,16,'rank2')
    def test_gain(self):
        p=self.panel;self.assertEqual(p['selected'],'rank2');self.assertGreater(p['top1'],p['linear_top1']);self.assertGreater(p['top1'],p['fixed_top1']);self.assertEqual(p['payload_bytes'],p['fixed_bytes'])
    def test_scope_and_semantics(self):
        op,s,x,y=self.op,self.scope,self.x,self.y
        for version in (replace(s,generation=2),replace(s,chart='other'),replace(s,source='other'),replace(s,objective='other')):
            self.assertEqual(op.score(version,x,y,budget=100_000_000,held_ids=ids('held',len(x))).status,'refused')
        self.assertEqual(op.score(s,x,y,budget=100_000_000,held_ids=ids('held',len(x)),objective_kind='exact_count').status,'refused')
    def test_shift_and_overlap(self):
        op,s,x,y=self.op,self.scope,self.x,self.y
        self.assertEqual(op.score(s,x*100,y,budget=100_000_000,held_ids=ids('held',len(x))).reason,'observable_shift')
        self.assertEqual(op.score(s,x,y,budget=100_000_000,held_ids=ids('fit',len(x))).status,'refused')
        self.assertEqual(op.score(s,x*float('nan'),y,budget=100_000_000,held_ids=ids('held',len(x))).status,'refused')
    def test_immutable_and_flags(self):
        op,s,x,y=self.op,self.scope,self.x,self.y
        with self.assertRaises(ValueError):op._learned.w.flags.writeable=True
        with self.assertRaises(AttributeError):op._scope=replace(s,generation=3)
        d=op.score(s,x,y,budget=100_000_000,held_ids=ids('held',len(x)));self.assertFalse(d.execution_permitted or d.authority_write_permitted)
    def test_bounded_calls(self):
        op,s,x,y=self.op,self.scope,self.x,self.y
        call=LearnedScoreCall(op,s,x,y,tuple(ids('held',len(x))),1000000)
        self.assertGreater(dispatch_learned(call).numeric_reserved,0)
        self.assertEqual(dispatch_learned(replace(call,budget=1)).status,'deferred')
        self.assertEqual(op.score(s,x,y,held_ids=ids('held',len(x))).status,'refused')
        self.assertEqual(dispatch_learned(replace(call,x=np.zeros((1,513)),y=np.zeros((1,513)),held_ids=('h',))).status,'refused')
        self.assertEqual(dispatch_learned(replace(call,x=np.zeros((4097,16)),y=np.zeros((4097,16)),held_ids=tuple(ids('h',4097)))).status,'refused')
    def test_unified_dispatch_preserves_scope_budget_and_protection(self):
        from .library import dispatch
        from .learned_operator import UtilityCall
        op,scope,x,y=self.op,self.scope,self.x,self.y
        c=LearnedScoreCall(op,scope,x,y,tuple(ids('held',len(x))),1000000)
        self.assertEqual(dispatch(c).status,'candidate_only')
        self.assertEqual(dispatch(replace(c,budget=1)).status,'deferred')
        self.assertEqual(dispatch(replace(c,budget='bad')).status,'refused')
        self.assertEqual(dispatch(replace(c,objective_kind='exact_count')).status,'refused')
        self.assertFalse(dispatch(c).execution_permitted or dispatch(c).source_authority)
        rng=np.random.default_rng(20291);a=rng.uniform(-1,1,(128,2));b=rng.uniform(-1,1,(64,2));gain=lambda v:2*v[:,0]+.1*v[:,1]
        u=AdaptiveUtility(scope,'rank',(a,gain(a)),(b,gain(b)),ids('f',128),ids('c',64),base_cost=4,extra_cost=2,price=.1)
        d=UtilityCall(u,scope,'rank',[.9,.2],'h',6)
        self.assertEqual(dispatch(d).payload.extra,2)
        self.assertEqual(dispatch(replace(d,protected=True)).payload.extra,0)
        self.assertEqual(dispatch(replace(d,budget='bad')).status,'refused')
        self.assertEqual(dispatch(replace(d,utility=object())).status,'refused')
    def test_additive_protected(self):
        _,_,_,_,p=panel(20279,16,'additive');self.assertEqual(p['selected'],'linear')
    def test_utility(self):
        rng=np.random.default_rng(20291);x=rng.uniform(-1,1,(128,2));a=rng.uniform(-1,1,(64,2));gain=lambda x:2*x[:,0]+.1*x[:,1]
        u=AdaptiveUtility(self.scope,'rank',(x,gain(x)),(a,gain(a)),ids('f',128),ids('c',64),base_cost=4,extra_cost=2,price=.1)
        base=lambda **kw:u.decide(self.scope,'rank',[.9,.2],held_id='h',budget=6,**kw)
        self.assertEqual(base().extra,2);self.assertEqual(base(protected=True).extra,0)
        self.assertEqual(u.decide(self.scope,'count',[.9,.2],held_id='h',budget=6).status,'refused')
        self.assertEqual(u.decide(self.scope,'rank',[.9,.2],held_id='h',budget=5).extra,0)
        self.assertEqual(u.decide(self.scope,'rank',[100,.2],held_id='h',budget=6).extra,0)
        self.assertFalse(base().execution_permitted or base().authority_write_permitted)
    def test_utility_split(self):
        a=np.ones((64,2));z=np.ones(64)
        with self.assertRaises(ValueError):AdaptiveUtility(self.scope,'rank',(a,z),(a,z),ids('a',64),ids('a',64),base_cost=1,extra_cost=1,price=.1)


def utility_confirm():
    out=[]
    for seed in (20501,20507,20519):
        rng=np.random.default_rng(seed);scope=Scope('s'+str(seed),'chart',1,'utility')
        def data(n):
            x=rng.uniform(-1,1,(n,3));return x,2*x[:,0]+.3*x[:,1]+rng.normal(scale=.05,size=n)
        x,z=data(256);a,b=data(128);h,t=data(256)
        u=AdaptiveUtility(scope,'rank',(x,z),(a,b),ids('f',len(x)),ids('c',len(a)),base_cost=4,extra_cost=2,price=.1)
        protected=np.arange(len(h))%4==0
        take=np.array([bool(u.decide(scope,'rank',row,held_id=f'h{i}',budget=6,protected=bool(protected[i])).extra) for i,row in enumerate(h)])
        eligible=np.flatnonzero(~protected);fixed=np.zeros(len(h),bool);fixed[rng.choice(eligible,size=take.sum(),replace=False)]=True
        out.append(dict(seed=seed,n=len(h),extra_count=int(take.sum()),protected_extra=int(take[protected].sum()),adaptive_net=float(np.sum((t-.2)*take)),fixed_equal_cost_net=float(np.sum((t-.2)*fixed)),all_eligible_net=float(np.sum((t-.2)*~protected)),hidden_shift_net=float(np.sum((-t-.2)*take))))
    return out


def confirm():
    rows=[panel(s,d,k)[-1] for s in (20411,20431,20441) for d in (16,32) for k in ('rank2','additive','dense')]
    return rows

if __name__=='__main__':unittest.main()
