import os,random,math,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from . import navigation_overflow_gate as mod
from .navigation_multirole import MultiRoleNavigationIntent,RoleReadConstraint
from .extraction import NavigationSeed
from .test_navigation_multirole import fixture

def panel(c,k,n=128,kind='sparse',order='random'):
    w,i,b=fixture(c,820017+k,6,6,n,'heterogeneous')
    q=i.request;rng=random.Random(920013+k)
    # Explicit test producer data, not authored/native geometry. Preserve one
    # actual immutable HKB Map with domain/filter/conflict variation.
    cue=q.cue;u=tuple(x/math.hypot(*cue) for x in cue)
    threshold=.7;max_seeds=4+k%8
    if kind=='sparse':cue=tuple(x if j in (1,9,24,40,52,61) else 0. for j,x in enumerate(cue));u=tuple(x/math.hypot(*cue) for x in cue)
    candidates=[];duplicate=[]
    for j,cand in enumerate(b.candidates):
        a=(.95 if kind in ('crowded','tie','duplicate') and j<n*3//4 else .95 if j<3 else -.2)
        if kind=='boundary':a=.7 if j<n//2 else -.2
        if kind=='zero_hit':a=-.2
        if kind=='tie' and j<n*3//4:vec=cue
        elif kind=='duplicate' and j<n*3//4:vec=cue;cand=replace(cand,subject=b.candidates[0].subject)
        else:
            x=tuple(rng.gauss(0,1) for _ in u);d=math.fsum(a*b for a,b in zip(u,x));v=tuple(a-d*b for a,b in zip(x,u));norm=math.hypot(*v);vec=tuple(a*b+math.sqrt(1-a*a)*d/norm for b,d in zip(u,v))
        if kind=='subnormal' and j%5==0:vec=tuple(x*1e-320 for x in vec)
        zone=2 if kind=='zone' and j%3!=0 else cand.zone
        candidates.append(replace(cand,vector=vec,zone=zone))
    if kind=='unknown':candidates.append(NavigationSeed('unknown',1,cue))
    if kind=='malformed':candidates[-1]=replace(candidates[-1],vector=(0.,)*64)
    if order=='random':rng.shuffle(candidates)
    elif order=='last':candidates.reverse()
    if kind=='duplicate':candidates.append(candidates[0])
    i=replace(i,max_candidates=256,max_seeds=max_seeds,request=replace(q,cue=cue,min_score=threshold,active_zones=(1,) if kind=='zone' else ()))
    return w,i,replace(b,candidates=tuple(candidates))

def oracle(w,i,b):
    q=i.request;u=tuple(x/math.hypot(*q.cue) for x in q.cue);best={};valid=len(b.candidates)<=i.max_candidates
    for j,c in enumerate(b.candidates[:i.max_candidates]):
        if q.active_zones and c.zone not in q.active_zones:continue
        if c.subject not in w.entities:valid=False;continue
        norm=math.hypot(*c.vector)
        if not norm or not math.isfinite(norm):valid=False;continue
        s=max(-1.,min(1.,math.fsum(a*(d/norm) for a,d in zip(u,c.vector))))
        if s>=q.min_score and (c.subject not in best or (s,-c.zone)>best[c.subject]):best[c.subject]=(s,-c.zone)
    ordered=tuple(sorted(best,key=lambda s:(-best[s][0],s,-best[s][1])))
    return valid,best,ordered

class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_equal_budget_oracle(self):
        for k,kind in enumerate(('sparse','crowded','tie','duplicate','boundary','subnormal','zone','unknown','malformed','zero_hit')):
            w,i,b=panel(self.c,k,64,kind);valid,best,ordered=oracle(w,i,b)
            for cap in (0,8,1024,4096,12000,50000,1000000):
                for method in ('early','early_sparse','late','exact','screened','adaptive_spread'):
                    a=mod.read_complete_gate(self.b,w,i,b,budget=cap,method=method)
                    self.assertLessEqual(a.work_units,cap)
                    if a.status=='overflow_witness':
                        subjects={b.candidates[n].subject for n in a.overflow_witness_indices}
                        self.assertEqual(len(subjects),i.max_seeds+1);self.assertLessEqual(subjects,set(best))
                        self.assertGreater(a.lower_bound,i.max_seeds);self.assertIsNone(a.exact_qualified_count);self.assertFalse(a.hits or a.role_partition)
                    elif a.status=='complete':
                        self.assertTrue(valid and len(best)<=i.max_seeds)
                        self.assertEqual(tuple(h.subject for h in a.hits),ordered)
                        self.assertEqual(tuple((h.score,-h.zone) for h in a.hits),tuple(best[x] for x in ordered))
                        for part in a.role_partition:
                            self.assertEqual(part.applicable,tuple(x for x in ordered if w.entities[x]==w.schema[part.role].domain))
                            self.assertEqual(part.mismatch,tuple(x for x in ordered if w.entities[x]!=w.schema[part.role].domain))
                    elif cap==1000000:self.assertFalse(valid and len(best)<=i.max_seeds,(kind,method,a))
                    else:self.assertFalse(a.hits)
    def test_sparse_exact_replay_extremes_and_ties(self):
        from .navigation_screen import independent_scan,_Meter
        rng=random.Random(9117)
        for k in range(50):
            w,i,b=panel(self.c,k,32,'sparse')
            cue=tuple((rng.gauss(0,1)*10.**rng.randint(-315,280) if j%(2+k%11)==0 else (-0. if j%2 else 0.)) for j in range(64))
            if not any(x!=0 for x in cue):continue
            i=replace(i,request=replace(i.request,cue=cue,min_score=rng.uniform(-1,1)))
            # Actual immutable HKB unchanged, external test cues include extremes.
            cand=[]
            for j,h in enumerate(b.candidates):
                v=tuple(x*1e-315 for x in h.vector) if j%3==0 else h.vector
                cand.append(replace(h,vector=v))
            b=replace(b,candidates=tuple(cand))
            a=independent_scan(w,i,b,_Meter(1000000))
            c=mod._independent_sparse_scan(w,i,b,_Meter(1000000))
            self.assertEqual((a.hits,a.qualified,a.complete_batch,a.scanned),(c.hits,c.qualified,c.complete_batch,c.scanned))
    def test_sparse_bitwise_threshold_signed_zero(self):
        import struct
        from .navigation_screen import independent_scan,_Meter
        from .extraction import _vector
        rng=random.Random(47109)
        w,i,b=panel(self.c,41,32,'sparse')
        base=b.candidates[0];ties=(b.candidates[0],b.candidates[1])
        for k in range(400):
            q=tuple(rng.uniform(-1,1)*10.**rng.randint(-300,280) if j%(2+k%11)==0 else (-0. if j%2 else 0.) for j in range(64))
            if k%4==0:q=tuple((-0. if j%2 else 0.) if j else 1. for j in range(64))
            if k%4==0:v=tuple(-0. if j!=1 else -1. for j in range(64))
            else:v=tuple(rng.uniform(-1,1)*10.**rng.randint(-315,281) for _ in range(64))
            u=_vector(q);x=_vector(v);score=max(-1.,min(1.,math.fsum(a*b for a,b in zip(u,x))))
            batch=replace(b,candidates=(replace(ties[0],vector=v),replace(ties[1],vector=v),replace(base,vector=v,zone=2)))
            for threshold in (max(-1.,math.nextafter(score,-math.inf)),score,min(1.,math.nextafter(score,math.inf))):
                req=replace(i.request,cue=q,min_score=threshold,active_zones=())
                ii=replace(i,request=req)
                a=independent_scan(w,ii,batch,_Meter(100000))
                c=mod._independent_sparse_scan(w,ii,batch,_Meter(100000))
                self.assertEqual((a.hits,a.qualified,a.complete_batch,a.scanned),(c.hits,c.qualified,c.complete_batch,c.scanned))
                self.assertEqual(tuple(struct.pack('>d',h.score) for h in a.hits),tuple(struct.pack('>d',h.score) for h in c.hits))
    def test_tampered_witness_and_partition_refuse(self):
        w,i,b=panel(self.c,1,64,'crowded','first')
        original=mod._early_producer
        def wrong(*a,**kw):
            hits,count,complete,w,examined=original(*a,**kw)
            return hits,count,complete,(w[0],)*len(w),examined
        with patch.object(mod,'_early_producer',wrong):
            a=mod.read_complete_gate(self.b,w,i,b,budget=1000000)
            self.assertEqual(a.status,'refused')
        w,i,b=panel(self.c,2,64,'sparse')
        original=mod._role_partition
        def omit(*a,**kw):
            p=original(*a,**kw);return (replace(p[0],applicable=p[0].applicable[:-1]),)+p[1:]
        with patch.object(mod,'_role_partition',omit):
            a=mod.read_complete_gate(self.b,w,i,b,budget=1000000)
            self.assertEqual(a.status,'refused')
    def test_stale_and_explicit_budget_prefix(self):
        w,i,b=panel(self.c,1,64,'crowded','first')
        x=w.revise(add=(self.c.Fact('later','scope','s0','r0','v8','source-b'),))
        self.assertEqual(mod.read_complete_gate(self.b,x,i,b,budget=1000000).status,'refused')
        a=mod.read_complete_gate(self.b,w,replace(i,max_candidates=2),b,budget=1000000)
        self.assertNotEqual(a.status,'complete');self.assertFalse(a.hits or a.role_partition)
        self.assertIsNone(a.exact_qualified_count)

if __name__=='__main__':unittest.main()
