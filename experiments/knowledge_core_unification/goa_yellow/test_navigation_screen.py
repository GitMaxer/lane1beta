import os,random,unittest,math
from unittest.mock import patch
from . import navigation_screen as screen_module
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import GraphRequest,NavigationBatch,NavigationSeed,_vector
from .navigation_read import NavigationIntent
from .navigation_screen import read_screened_navigation,_producer,_Meter,_score,_load
from .navigation_continuation import NavigationContinuation

def fixture(c,seed,n=128,kind='dense'):
    rng=random.Random(seed)
    q=tuple(rng.gauss(0,1) for _ in range(64))
    if kind=='sparse':q=tuple(q[i] if i in (0,7,23,63) else 0. for i in range(64))
    q=_vector(q)
    def rotated(a):
        u=[rng.gauss(0,1) for _ in q];proj=math.fsum(x*y for x,y in zip(u,q));v=_vector(tuple(x-proj*y for x,y in zip(u,q)))
        return tuple(a*x+math.sqrt(max(0.,1-a*a))*y for x,y in zip(q,v))
    threshold={'dense':.88,'medium':.55,'sparse':.88,'near':.7,'equal':1.,'negative':-.2,
               'subnormal':.88,'crowded':.7,'boundary_noise':.7,'tiny_cue':.88,'unknown':.88,'conflict':.88,'mixed_zone':.88}.get(kind,.88)
    entities={'v1':'V','v2':'V'};facts=[];candidates=[]
    tie=rotated(.7)
    if kind=='near':threshold=max(-1.,min(1.,math.fsum(x*y for x,y in zip(_vector(q),_vector(tie)))))
    for i in range(n):
        sub=f's{i}';entities[sub]='S';zone=1
        if kind=='mixed_zone' and i%2:zone=2
        if i==0:vec=q
        elif i==1 and kind in ('near','equal'):vec=tie if kind=='near' else q
        elif i==2 and kind=='near':vec=tuple(math.nextafter(x,math.inf) for x in tie)
        elif i==3 and kind=='near':vec=tuple(math.nextafter(x,-math.inf) for x in tie)
        elif i==1 and kind=='conflict':vec=q
        elif kind=='crowded':vec=rotated(rng.uniform(.72,.99))
        elif kind=='boundary_noise':vec=rotated(rng.uniform(.68,.70000000000001))
        else:vec=rotated(rng.uniform(-.6,.2))
        if kind=='subnormal' and i%7==0:vec=tuple(x*1e-320 for x in vec)
        if kind=='unknown' and i==n-1:sub='external-unknown'
        candidates.append(NavigationSeed(sub,zone,vec))
        if sub in entities:
            facts.append(c.Fact(f'f{i}','scope',sub,'r','v1','source-a'))
            if kind=='conflict' and i==1:facts.append(c.Fact('clash','scope',sub,'r','v2','source-b'))
    # duplicate geometry for a known subject, preserves best rank and tie zone.
    if n<256:candidates.append(NavigationSeed('s0',2,q))
    w=c.Map(entities,(c.Role('r','S','V',True),),tuple(facts))
    if kind=='tiny_cue':q=tuple(v*1e-320 for v in q)
    req=GraphRequest('orange-owner',w.version,'scope',('r',),cue=q,active_zones=(1,) if kind=='mixed_zone' else (),
                     min_score=threshold,expected_scope_version=w.scope_versions['scope'])
    intent=NavigationIntent(req,source_group='source-a' if kind=='conflict' else None,max_candidates=256,max_seeds=16)
    return w,intent,NavigationBatch(req.owner,w.version,req.context,tuple(candidates))

def signature(r):
    return r.status,r.reason,r.alternatives,r.selected_batch_complete,r.invariant_values,r.identity_verified,r.execution_permitted

class TestNavigationScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,n,method='screened',cap=1000000):
        return read_screened_navigation(self.b,w,i,n,budget=cap,method=method)
    def test_exact_and_independent_candidate_sets(self):
        for kind in ('dense','medium','sparse','near','equal','negative','subnormal','unknown','conflict','mixed_zone','crowded','boundary_noise','tiny_cue'):
            w,i,n=fixture(self.c,23892,64,kind)
            a=self.read(w,i,n);b=self.read(w,i,n,'exact')
            self.assertTrue(a.verified_candidate_set,(kind,a.read.reason))
            self.assertEqual(signature(a.read),signature(b.read),kind)
            self.assertEqual(signature(self.read(w,i,n,'adaptive').read),signature(b.read),kind)
            self.assertEqual(signature(self.read(w,i,n,'adaptive_spread').read),signature(b.read),kind)
            self.assertFalse(a.read.identity_verified or a.read.execution_permitted)
            if kind in ('negative','unknown','crowded'):self.assertFalse(a.read.selected_batch_complete)
            if kind=='conflict':
                self.assertEqual(a.read.alternatives[1].status,'conflict')
                self.assertEqual(a.read.alternatives[1].values,())
            if kind=='near':self.assertGreaterEqual(a.exact_fallbacks,1)
    def test_ties_and_budget(self):
        w,i,n=fixture(self.c,198,64,'equal')
        i=replace(i,max_seeds=1)
        a=self.read(w,i,n)
        self.assertTrue(a.verified_candidate_set);self.assertEqual(a.qualified_subjects,2)
        self.assertFalse(a.read.selected_batch_complete)
        limited=self.read(w,replace(i,max_candidates=1),n)
        self.assertTrue(limited.verified_candidate_set);self.assertEqual(limited.scanned_candidates,1)
        self.assertFalse(limited.read.selected_batch_complete)
        for cap in (0,4,8,64,1024,10000,50000):
            r=self.read(w,i,n,cap=cap)
            self.assertLessEqual(r.work_units,cap)
            if r.read.selected_batch_complete:self.assertTrue(r.verified_candidate_set)
    def test_stale_unknown_and_malformed(self):
        w,i,n=fixture(self.c,198,64,'dense')
        revised=w.revise(add=(self.c.Fact('later','scope','s0','r','v2','new-source'),))
        self.assertEqual(self.read(revised,i,n).read.status,'refused')
        cand=replace(n.candidates[2],vector=(0.,)*64)
        r=self.read(w,i,replace(n,candidates=n.candidates[:2]+(cand,)+n.candidates[3:]))
        self.assertFalse(r.read.selected_batch_complete);self.assertTrue(r.verified_candidate_set)

    def test_independent_replay_rejects_forged_omission(self):
        w,i,n=fixture(self.c,198,64,'conflict')
        original=screen_module._producer
        def omit(*args,**kwargs):
            r=original(*args,**kwargs)
            return replace(r,hits=r.hits[:1],qualified=1)
        with patch.object(screen_module,'_producer',omit):
            r=self.read(w,i,n)
        self.assertEqual(r.read.status,'refused')
        self.assertEqual(r.read.reason,'independent_candidate_set_mismatch')
        self.assertFalse(r.verified_candidate_set)
        self.assertFalse(r.read.alternatives)
    def test_adaptive_work_avoids_crowded_fallback(self):
        for kind in ('crowded','boundary_noise'):
            w,i,n=fixture(self.c,198,128,kind)
            a=self.read(w,i,n);b=self.read(w,i,n,'adaptive')
            self.assertEqual(signature(a.read),signature(b.read))
            self.assertLess(b.work_units,a.work_units)
            self.assertLessEqual(b.exact_fallbacks,8)
    def test_random_float_boundary_never_rejects_qualified(self):
        rng=random.Random(938122)
        for j in range(400):
            q=tuple(rng.gauss(0,1) for _ in range(64));q=_vector(q)
            raw=tuple(rng.gauss(0,1)*10.**rng.randint(-300,280) for _ in range(64))
            n=_vector(raw);true=max(-1.,min(1.,math.fsum(x*y for x,y in zip(_vector(q),n))))
            order=sorted(range(64),key=lambda i:-abs(q[i]));p=tuple(order[:24])
            u=_vector(q);tail=math.nextafter(math.hypot(*(u[i] for i in order[24:]))+2.**-40,math.inf)
            m=_Meter(100000);x,norm=_load(raw,m)
            for threshold in (math.nextafter(true,-math.inf),true,math.nextafter(true,math.inf)):
                score,pruned,_=_score(u,x,norm,tuple(range(64)),p,tail,threshold,m)
                if pruned:self.assertLess(true,threshold)
                else:self.assertEqual(score,true)

if __name__=='__main__':unittest.main()
