import gc
import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import _cos,code_from64
from .role_screen import PreparedRoleSession,role_bounds,approximate_dot,STORAGES
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class CompactRoleTests(unittest.TestCase):
    def test_four_precisions_exact_randomized_role_intervals(self):
        comparisons=intervals=0
        for seed,width,roles in ((8421,256,(24,24,16)),(8429,512,(16,32,16)),(8431,256,(20,20,24))):
            b,rng=make_bank(seed,width,64,4,roles);pin=b.fingerprint();c0=b.pages[0].code;a0=activation(b,c0)
            s=PreparedRoleSession(b,max_prepared_bytes=64*(64*sum(d.itemsize for d in STORAGES.values())+3*4*len(STORAGES)))
            prepared={(i,m):s.prepare_role(i,c0,a0,storage=m) for i in range(3) for m in STORAGES}
            self.assertEqual(s.prepared_bytes,64*(64*15+48))
            for i in range(12):
                c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[i].code.fields]);a=activation(b,c,2+i%3)
                for role in range(3):
                    q=c.fields[role];qn=np.linalg.norm(q);z=a.zones[:1] if i%2 else a.zones
                    d=s.read(c,a,active=(role,),limit=2,threshold=.2,zones=z)
                    rs=[]
                    for m in STORAGES:
                        p=prepared[role,m];r=s.read_screened(p,c,a,threshold=.2,limit=2,zones=z)
                        self.assertEqual(records(r.receipt),records(d));comparisons+=1;rs.append(r.receipt)
                        self.assertEqual(r.stats.storage,m)
                        self.assertEqual(p.logical_bytes,64*(roles[role]*STORAGES[m].itemsize+4))
                        self.assertEqual(p.build_source_bytes,64*roles[role]*4)
                        for block in p.blocks:
                            self.assertFalse(block.matrix.flags.writeable);ap,lo,hi,err=role_bounds(block,q)
                            exact=np.array([_cos(q,x.payload[b.layout.slices[role]],qn) for x in block.pages])
                            self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(exact<=hi));self.assertTrue(np.all(np.abs(ap-exact)<=err+1e-14));intervals+=len(exact)
                        if m.startswith('int'):
                            self.assertGreater(r.stats.promotion_bytes_total,0);self.assertGreater(r.stats.max_cos_error_bound,.00001)
                        else:self.assertEqual(r.stats.promotion_bytes_total,0)
                    s.qualify_results(*rs,activation=a)
            self.assertEqual(pin,b.fingerprint())
        self.assertEqual(comparisons,432);self.assertEqual(intervals,27648)

    def test_quantized_near_ties_and_native_threshold_boundaries(self):
        count=intervals=0;raw_fail={m:0 for m in STORAGES}
        for seed in range(9351,9363):
            rng=np.random.default_rng(seed);lay=Layout((16,32,16) if seed%2 else (24,24,16),512 if seed%2 else 256)
            b=NativeKnowledgeCore(1,lay,capacity=32,seed=seed);q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);role=seed%3;base=rng.normal(size=lay.roles[role])
            for i in range(32):
                c=q.replace(ROLES[role],base+rng.normal(0,10.**(-11+i%6),size=base.shape))
                a=activation(b,c);self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
            a=activation(b,q);s=PreparedRoleSession(b,max_prepared_bytes=100000)
            screens={m:s.prepare_role(role,q,a,storage=m) for m in STORAGES};v=q.fields[role];qn=np.linalg.norm(v)
            leaf=screens['fp64'].blocks[0];exact=np.array([_cos(v,p.payload[lay.slices[role]],qn) for p in leaf.pages]);t=float(np.median(exact))
            exact_order=sorted(range(len(exact)),key=lambda i:(-exact[i],leaf.pages[i].key))
            for m,screen in screens.items():
                block=screen.blocks[0];ap,lo,hi,err=role_bounds(block,v)
                self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(exact<=hi));intervals+=len(exact)
                raw=sorted(range(len(ap)),key=lambda i:(-ap[i],block.pages[i].key));raw_fail[m]+=int(raw[:2]!=exact_order[:2])
                for threshold in (np.nextafter(t,-np.inf),t,np.nextafter(t,np.inf)):
                    for limit in (1,2,7,None):
                        p=s.read_screened(screen,q,a,threshold=float(threshold),limit=limit).receipt;d=s.read(q,a,active=(role,),threshold=float(threshold),limit=limit)
                        self.assertEqual(records(p),records(d));count+=1
        self.assertEqual(count,576);self.assertEqual(intervals,1536);self.assertGreater(raw_fail['int8'],0);self.assertGreater(raw_fail['int16'],0)

    def test_integer_endpoint_subnormal_and_overflow_guard(self):
        lay=Layout();b=NativeKnowledgeCore(1,lay,capacity=3)
        q=HarmonicCode.from_fields(lay,[np.r_[1.,np.full(d-1,1e-39)] for d in lay.roles]);fields=[np.r_[0.,1.,np.full(d-2,-1e-39)] for d in lay.roles]
        for i,c in enumerate((q,HarmonicCode.from_fields(lay,fields),HarmonicCode.from_fields(lay,[-f for f in q.fields]))):
            a=activation(b,c);self.assertTrue(b.acquire(f'e{i}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
        a=activation(b,q);s=PreparedRoleSession(b,max_prepared_bytes=20000)
        for m in ('int16','int8'):
            screen=s.prepare_role(0,q,a,storage=m);block=screen.blocks[0]
            self.assertTrue(np.all(np.abs(block.matrix.astype(np.int64))<=np.iinfo(STORAGES[m]).max))
            orig=np.stack([p.payload[lay.slices[0]] for p in block.pages]).astype(float);rec=block.matrix.astype(float)*block.scale
            self.assertTrue(np.all(np.linalg.norm(orig-rec,axis=1)<=block.quant_l2_bound))
            for t in (-1.,0.,1.,1e-38):
                x=s.read_screened(screen,q,a,threshold=t,limit=None).receipt;y=s.read(q,a,active=(0,),threshold=t,limit=None)
                self.assertEqual(records(x),records(y))
            with self.assertRaises(ValueError):role_bounds(block,np.full(lay.roles[0],np.finfo(np.float32).max,dtype=np.float32))
            with self.assertRaises(ValueError):approximate_dot(replace(block,scale=np.inf),q.fields[0])
            with self.assertRaises(ValueError):approximate_dot(replace(block,matrix=block.matrix.astype(np.float64)),q.fields[0])
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(ValueError):code_from64(np.full(64,1e300),lay)

    def test_compact_budget_source_scope_and_stale(self):
        b,_=make_bank(n=32,zones=4);c=b.pages[0].code;full=activation(b,c);limited=activation(b,c,2);d=b.layout.roles[0]
        n=sum(p.zone in limited.zones for p in b.pages);cap=n*(4*d+4)
        s=PreparedRoleSession(b,max_prepared_bytes=cap)
        with self.assertRaises(MemoryError):s.prepare_role(0,c,limited,storage='fp64')
        p=s.prepare_role(0,c,limited,storage='int16');self.assertEqual(p.logical_bytes,n*(2*d+4));self.assertEqual(p.build_source_bytes,n*d*4)
        with self.assertRaises(ValueError):s.read_screened(p,c,full)
        with self.assertRaises(ValueError):s.prepare_role(0,c,limited,storage='bogus')
        with self.assertRaises(ValueError):s.read_screened(replace(p),c,limited)
        a=s.read_screened(p,c,limited);self.assertIs(s.qualify_result(a.receipt,activation=limited),a.receipt)
        del p;gc.collect();self.assertEqual(s.prepared_bytes,0)
        p=s.prepare_role(0,c,limited,storage='fp32');self.assertEqual(p.logical_bytes,cap)
        z=full.zones[0];self.assertTrue(b.learn(full,Event(c.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.read_screened(p,c,limited)

if __name__=='__main__':unittest.main()
