import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore


class HybridScreenTests(unittest.TestCase):
    def test_exact_mixed_masks_phase_and_adaptive_pair_order(self):
        comparisons=0
        for width,roles in ((256,(24,24,16)),(512,(16,32,16))):
            b,rng=make_bank(seed=951+width,width=width,n=64,roles=roles);pin=b.fingerprint();c0=b.pages[0].code;full=activation(b,c0);s=HybridScreenSession(b,max_prepared_bytes=1000000);p=[s.prepare_role(i,c0,full,storage=m) for i,m in enumerate(('fp32','int16','int8'))]
            chart=LocalPhaseChart.gaussian(b.layout,2,seed=96)
            for i in range(12):
                c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[i].code.fields]);a=activation(b,c,2+i%3);z=a.zones[:1] if i%4==0 else a.zones
                kw=dict(chart=chart,delta=[.2,-.4],phase_roles=('object','context')) if i%3==0 else {}
                for mask in ((0,1,2),(1,0),(2,0),(0,)):
                    for threshold,limit in ((-.2,1),(.2,2),(.8,None)):
                        d=s.read(c,a,active=mask,threshold=threshold,limit=limit,zones=z,adaptive_order=bool(i%2),**kw)
                        r=s.read_hybrid_C(tuple(p[k] for k in mask),c,a,threshold=threshold,limit=limit,zones=z,adaptive_order=bool(i%2),**kw)
                        self.assertEqual(records(r.receipt),records(d));comparisons+=1
                        self.assertLessEqual(r.stats.pages_exact_roles,r.stats.pages_screened);self.assertEqual(r.receipt.activation_pin,d.activation_pin);self.assertIs(s.qualify_result(r.receipt,activation=a),r.receipt)
            self.assertEqual(pin,b.fingerprint())
        self.assertEqual(comparisons,288)

    def test_full_R08_parity_and_near_tie_lexical_rank(self):
        for seed in range(9581,9587):
            rng=np.random.default_rng(seed);lay=Layout(width=256 if seed%2 else 512);b=NativeKnowledgeCore(1,lay,capacity=24,seed=seed)
            base=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles])
            for i in range(24):
                c=HarmonicCode.from_fields(lay,[v+rng.normal(0,10.**(-10+i%5),size=len(v)) for v in base.fields]);a=activation(b,c)
                self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
            a=activation(b,q);s=HybridScreenSession(b,max_prepared_bytes=100000);screens=tuple(s.prepare_role(i,q,a,storage='int16') for i in range(3));m=MultiScreenSession(b,max_prepared_bytes=200000);prep=m.prepare_C(q,a,storage='fp32')
            native,_=b.recall(q,a,threshold=-1,limit=24);mid=float(np.median([h.score for h in native]))
            for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
                for k in (1,2,7,None):
                    r=s.read_hybrid_C(screens,q,a,threshold=float(t),limit=k).receipt;d=s.read(q,a,threshold=float(t),limit=k);p=m.read_screened_C(prep,q,a,threshold=float(t),limit=k).receipt
                    self.assertEqual(records(r),records(d));self.assertEqual(records(r),records(p))

    def test_native_zero_pairs_lazy_skip_and_exact_source_guards(self):
        lay=Layout();rng=np.random.default_rng(152)
        for seed in range(1,100):
            b=NativeKnowledgeCore(1,lay,capacity=4,seed=seed);ha,sa=b.operator.maps[0][0];collision=next(((i,j)for i in range(len(ha))for j in range(i+1,len(ha))if ha[i]==ha[j]),None)
            if collision:break
        else:self.fail('CountSketch collision absent')
        i,j=collision;v=np.zeros(lay.roles[0]);v[i]=1;v[j]=-sa[i]/sa[j];x=next(k for k in range(len(v)) if ha[k]!=ha[i]);base=HarmonicCode.from_fields(lay,[v,rng.normal(size=lay.roles[1]),rng.normal(size=lay.roles[2])]);cs=[]
        for k,eps in enumerate((0.,1e-8,1e-6,1e-5)):
            y=v.copy();y[x]=eps;c=base.replace('object',y);a=activation(b,c);self.assertTrue(b.acquire(f'z{k}',c,a,Event(c.fingerprint,k+1,0,1,1,.95,True)));cs.append(c)
        self.assertEqual(float(np.linalg.norm(b.pages[0].payload[lay.slices[3]])),0.)
        s=HybridScreenSession(b,max_prepared_bytes=100000);a=activation(b,cs[0]);screens=tuple(s.prepare_role(i,cs[0],a,storage='fp32') for i in range(2))
        for c in cs:
            a=activation(b,c);r=s.read_hybrid_C(screens,c,a,threshold=-1,limit=None);d=s.read(c,a,active=(0,1),threshold=-1,limit=None);self.assertEqual(records(r.receipt),records(d))
        empty=b.plan(cs[0],[0.],[0.],[.5]*4,1);e=s.read_hybrid_C(screens,cs[0],empty);self.assertFalse(e.receipt.hits);self.assertEqual(e.receipt.counts.query_interactions,0);self.assertEqual(e.stats.local_matrix_bytes_read,0)
        with self.assertRaises(ValueError):s.read_hybrid_C((screens[0],screens[0]),cs[0],activation(b,cs[0]))
        with self.assertRaises(ValueError):s.read_hybrid_C((screens[0],replace(screens[1])),cs[0],activation(b,cs[0]))
        a=activation(b,cs[0]);r=s.read_hybrid_C(screens,cs[0],a);self.assertIs(s.qualify_result(r.receipt,activation=a),r.receipt);z=a.zones[0];self.assertTrue(b.learn(a,Event(cs[0].fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.read_hybrid_C(screens,cs[0],a)

    def test_only_canonical_role_prepared_payload_and_zone_scope(self):
        b,_=make_bank(n=64,zones=4);c=b.pages[0].code;a=activation(b,c);part=activation(b,c,1);n=sum(p.zone in part.zones for p in b.pages);s=HybridScreenSession(b,max_prepared_bytes=n*(64*4+12))
        screens=tuple(s.prepare_role(i,c,part,storage='fp32') for i in range(3));self.assertEqual(s.prepared_bytes,n*268);self.assertEqual(sum(p.build_source_bytes for p in screens),n*256)
        with self.assertRaises(ValueError):s.read_hybrid_C(screens,c,a)
        p=s.read_hybrid_C(screens,c,a,zones=part.zones,threshold=-1,limit=2);d=s.read(c,a,zones=part.zones,threshold=-1,limit=2);self.assertEqual(records(p.receipt),records(d))
        foreign=HybridScreenSession(b,max_prepared_bytes=100000).prepare_role(1,c,a)
        with self.assertRaises(ValueError):s.read_hybrid_C((screens[0],foreign),c,part)

if __name__=='__main__':unittest.main()
