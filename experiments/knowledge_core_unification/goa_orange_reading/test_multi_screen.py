import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart,_cos
from .role_screen import STORAGES
from .multi_screen import MultiScreenSession,block_bounds
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,Page,PAIRS


class MultiScreenTests(unittest.TestCase):
    def test_exact_full_mixed_role_phase_and_interaction_intervals(self):
        comparisons=intervals=0
        for width,roles in ((256,(24,24,16)),(512,(16,32,16))):
            b,rng=make_bank(seed=917+width,width=width,n=64,roles=roles);before=b.fingerprint();c0=b.pages[0].code;a0=activation(b,c0);s=MultiScreenSession(b,max_prepared_bytes=8*1024*1024)
            masks=((0,1,2),(1,0),(2,1),(0,));prepared={(m,st):s.prepare_C(c0,a0,active=m,storage=st) for m in masks for st in STORAGES}
            chart=LocalPhaseChart.gaussian(b.layout,2,seed=133)
            for i in range(8):
                c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[i].code.fields]);a=activation(b,c,2+i%3);z=a.zones[:1] if i%2 else a.zones
                kw={'chart':chart,'delta':[.2,-.1],'phase_roles':('object','context')} if i%3==0 else {}
                oriented=chart.orient(c,kw['delta'],kw['phase_roles']) if kw else c
                for mask in masks:
                    q,_=b.compose(oriented,mask)
                    for threshold,limit in ((-.2,1),(.2,2),(.8,None)):
                        d=s.read(c,a,active=mask,threshold=threshold,limit=limit,zones=z,**kw)
                        for st in STORAGES:
                            p=prepared[mask,st];r=s.read_screened_C(p,c,a,threshold=threshold,limit=limit,zones=z,**kw)
                            self.assertEqual(records(r.receipt),records(d));comparisons+=1
                            self.assertLessEqual(r.stats.pages_exact,r.stats.pages_screened);self.assertIs(s.qualify_result(r.receipt,activation=a),r.receipt)
                    for st in STORAGES:
                        for g in prepared[mask,st].groups:
                            for block in g.blocks:
                                v=q[b.layout.slices[block.index]];ap,lo,hi,err,_,_,_=block_bounds(block,v);qn=np.linalg.norm(v)
                                ex=np.array([_cos(v,p.payload[b.layout.slices[block.index]],qn) for p in g.pages])
                                self.assertTrue(np.all(lo<=ex));self.assertTrue(np.all(ex<=hi));self.assertTrue(np.all(np.abs(ap-ex)<=err+1e-14));intervals+=len(ex)
            self.assertEqual(before,b.fingerprint())
        self.assertEqual(comparisons,768);self.assertEqual(intervals,53248)

    def test_native_zero_and_nearzero_CountSketch_cosines(self):
        lay=Layout();rng=np.random.default_rng(882)
        for seed in range(1,100):
            b=NativeKnowledgeCore(1,lay,capacity=5,seed=seed);ha,sa=b.operator.maps[0][0]
            collision=next(((i,j) for i in range(len(ha)) for j in range(i+1,len(ha)) if ha[i]==ha[j]),None)
            if collision:break
        else:self.fail('deterministic sketch collision absent')
        i,j=collision;v=np.zeros(lay.roles[0]);v[i]=1.;v[j]=-sa[i]/sa[j];other=next(k for k in range(len(v)) if ha[k]!=ha[i]);base=HarmonicCode.from_fields(lay,[v,rng.normal(size=lay.roles[1]),rng.normal(size=lay.roles[2])]);cs=[]
        for k,eps in enumerate((0.,1e-8,1e-7,1e-6,1e-5)):
            x=v.copy();x[other]=eps;c=base.replace('object',x);a=activation(b,c);self.assertTrue(b.acquire(f'z{k}',c,a,Event(c.fingerprint,k+1,0,1,1,.95,True)));cs.append(c)
        self.assertEqual(float(np.linalg.norm(b.pages[0].payload[lay.slices[3]])),0.)
        s=MultiScreenSession(b,max_prepared_bytes=100000);screens={m:s.prepare_C(cs[0],activation(b,cs[0]),active=(0,1),storage=m) for m in STORAGES}
        zero_count=0;valid_count=0
        for c in cs:
            a=activation(b,c);q,_=b.compose(c,(0,1));v=q[lay.slices[3]];qn=np.linalg.norm(v)
            for m,p in screens.items():
                block=p.groups[0].blocks[-1];ap,lo,hi,err,z,lb,pb=block_bounds(block,v);zero_count+=z;valid_count+=len(ap)-z
                ex=np.array([_cos(v,page.payload[lay.slices[3]],qn) for page in p.groups[0].pages])
                self.assertTrue(np.all(lo<=ex));self.assertTrue(np.all(ex<=hi))
                r=s.read_screened_C(p,c,a,threshold=-1,limit=None).receipt;d=s.read(c,a,active=(0,1),threshold=-1,limit=None)
                self.assertEqual(records(r),records(d))
        self.assertGreater(zero_count,0);self.assertGreater(valid_count,0)

    def test_fp32_full_near_ties_and_threshold_boundaries(self):
        comparisons=0
        for seed in range(9481,9489):
            rng=np.random.default_rng(seed);lay=Layout(width=256 if seed%2 else 512);b=NativeKnowledgeCore(1,lay,capacity=24,seed=seed)
            base=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles])
            for i in range(24):
                c=HarmonicCode.from_fields(lay,[v+rng.normal(0,10.**(-10+i%5),size=len(v)) for v in base.fields]);a=activation(b,c)
                self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
            a=activation(b,q);s=MultiScreenSession(b,max_prepared_bytes=200000);screens={m:s.prepare_C(q,a,storage=m) for m in STORAGES}
            native,_=b.recall(q,a,threshold=-1,limit=24);mid=float(np.median([h.score for h in native]))
            for threshold in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
                for limit in (1,2,7,None):
                    d=s.read(q,a,threshold=float(threshold),limit=limit)
                    for p in screens.values():
                        r=s.read_screened_C(p,q,a,threshold=float(threshold),limit=limit).receipt;self.assertEqual(records(r),records(d));comparisons+=1
        self.assertEqual(comparisons,384)

    def test_explicit_cap_zone_scope_forged_stale_overflow_and_empty(self):
        b,_=make_bank(n=32,zones=4);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,1);n=sum(p.zone in part.zones for p in b.pages);width=sum(b.layout.slices[i].stop-b.layout.slices[i].start for i in (0,1,3));cap=n*(width*4+3*12)
        s=MultiScreenSession(b,max_prepared_bytes=cap)
        with self.assertRaises(MemoryError):s.prepare_C(c,part,active=(0,1),storage='fp64')
        p=s.prepare_C(c,part,active=(0,1),storage='fp32');self.assertEqual(p.logical_bytes,cap);self.assertEqual(p.build_source_bytes,n*width*4)
        with self.assertRaises(ValueError):s.read_screened_C(p,c,full)
        with self.assertRaises(ValueError):s.read_screened_C(replace(p),c,part)
        with self.assertRaises(ValueError):MultiScreenSession(b,max_prepared_bytes=cap).read_screened_C(p,c,part)
        r=s.read_screened_C(p,c,part);self.assertIs(s.qualify_result(r.receipt,activation=part),r.receipt)
        empty=b.plan(c,[0.]*4,[0.]*4,[.5]*4,1);e=s.read_screened_C(p,c,empty);self.assertFalse(e.receipt.hits);self.assertEqual(e.receipt.counts.query_interactions,0);self.assertEqual(e.stats.local_matrix_bytes_read,0)
        # Deliberate out-of-contract private corruption of an interaction
        # block with huge finite FP32 values (not a legitimate acquisition).
        old=b.pages[0];bad=old.payload.copy();bad[b.layout.slices[3]]=np.finfo(np.float32).max
        b._pages[old.key]=Page(old.key,old.zone,old.revision,bad,old.protected,old.event,old.layout)
        corrupted=MultiScreenSession(b,max_prepared_bytes=100000)
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(ValueError):corrupted.prepare_C(c,full,active=(0,1),storage='int16')
        with self.assertRaises(ValueError):s.qualify_result(r.receipt)
        b._pages[old.key]=old;z=full.zones[0];self.assertTrue(b.learn(full,Event(c.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.read_screened_C(p,c,part)

if __name__=='__main__':unittest.main()
