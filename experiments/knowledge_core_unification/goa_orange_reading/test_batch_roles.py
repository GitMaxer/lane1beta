import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart
from .role_screen import PreparedRoleSession
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore


class CountingSession(PreparedRoleSession):
    checks=0
    def _check(self,*args,**kw):
        self.checks+=1;return super()._check(*args,**kw)


class BatchRoleTests(unittest.TestCase):
    def test_batch_same_exact_independent_role_receipts_mixed_formats(self):
        comparisons=0
        for width,roles in ((256,(24,24,16)),(512,(16,32,16))):
            b,rng=make_bank(seed=9301+width,width=width,n=96,roles=roles);pin=b.fingerprint();c0=b.pages[0].code;full=activation(b,c0);s=CountingSession(b,max_prepared_bytes=1000000);screens=tuple(s.prepare_role(i,c0,full,storage=m) for i,m in enumerate(('fp32','int16','int8')))
            chart=LocalPhaseChart.gaussian(b.layout,2,seed=919)
            for i in range(18):
                choice=rng.choice(len(b.pages),3,replace=False)
                if i%2==0:choice[:]=choice[0]
                c=HarmonicCode.from_fields(b.layout,[b.pages[int(j)].code.fields[k]+rng.normal(0,.1,size=b.layout.roles[k]) for k,j in enumerate(choice)]);a=activation(b,c,2+i%3);z=a.zones[:1] if i%6==0 else a.zones
                kw=dict(chart=chart,delta=[.2,-.4],phase_roles=('object','context')) if i%3==0 else {}
                thresholds=(-.2,.25,.5);limits=(1,2,None if i%4==0 else 2)
                old=s.checks;separate=tuple(s.read_screened(p,c,a,threshold=t,limit=k,zones=z,**kw) for p,t,k in zip(screens,thresholds,limits));self.assertEqual(s.checks-old,3)
                old=s.checks;batch=s.read_screened_roles(screens,c,a,thresholds=thresholds,limits=limits,zones=z,**kw);self.assertEqual(s.checks-old,1)
                for p,q in zip(separate,batch.results):
                    self.assertEqual(records(p.receipt),records(q.receipt));self.assertEqual(p.receipt.activation_pin,q.receipt.activation_pin)
                    self.assertEqual(p.receipt.certified_global_topk,q.receipt.certified_global_topk)
                    comparisons+=1
                self.assertLessEqual(batch.stats.source_digest_bytes,sum(p.receipt.counts.source_fingerprint_bytes for p in separate))
                self.assertEqual(batch.stats.rows_exact,sum(p.stats.rows_exact for p in separate));self.assertEqual(batch.stats.matrix_bytes_read,sum(p.stats.matrix_bytes_read for p in separate))
                self.assertEqual(batch.stats.prepared_bytes,s.prepared_bytes);self.assertEqual(batch.stats.phase_orientations,int(bool(kw)))
                self.assertEqual(s.qualify_results(*batch.receipts,activation=a),batch.receipts)
            self.assertEqual(pin,b.fingerprint())
        self.assertEqual(comparisons,108)

    def test_shared_source_digest_dedup_vs_distinct_role_sources(self):
        b,_=make_bank(n=32,zones=4);pages=b.pages;c=pages[0].code
        a=b.plan(c,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False);s=PreparedRoleSession(b,max_prepared_bytes=100000);screens=tuple(s.prepare_role(i,c,a,storage='fp32') for i in range(3))
        separate=tuple(s.read_screened(p,c,a,threshold=-1,limit=1) for p in screens);r=s.read_screened_roles(screens,c,a,thresholds=(-1,)*3,limits=(1,)*3)
        self.assertEqual({x.hits[0].page.key for x in r.receipts},{pages[0].key});self.assertEqual(r.stats.unique_source_hashes,1)
        self.assertEqual(r.stats.source_digest_bytes,b.layout.width*4);self.assertEqual(sum(x.receipt.counts.source_fingerprint_bytes for x in separate),3*b.layout.width*4)
        d=HarmonicCode(b.layout,tuple(pages[i].code.fields[i] for i in range(3)));a=b.plan(d,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False)
        q=s.read_screened_roles(screens,d,a,thresholds=(-1,)*3,limits=(1,)*3)
        self.assertEqual(tuple(x.hits[0].page.key for x in q.receipts),tuple(pages[i].key for i in range(3)));self.assertEqual(q.stats.unique_source_hashes,3);self.assertEqual(q.stats.source_digest_bytes,3*b.layout.width*4)
        # Memo is local to one batch, never cached across query or qualification.
        repeat=s.read_screened_roles(screens,d,a,thresholds=(-1,)*3,limits=(1,)*3);self.assertEqual(repeat.stats.source_digest_bytes,q.stats.source_digest_bytes)
        self.assertEqual(s.qualify_results(*q.receipts,activation=a),q.receipts)

    def test_lexical_ties_and_role_specific_limits(self):
        rng=np.random.default_rng(945);lay=Layout();c=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);b=NativeKnowledgeCore(1,lay,capacity=2)
        for i,k in enumerate(('z-last','a-first')):
            a=b.plan(c,[1.],[0.],[.5]*4,1,adaptive=False);self.assertTrue(b.acquire(k,c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
        a=b.plan(c,[1.],[0.],[.5]*4,1,adaptive=False);s=PreparedRoleSession(b,max_prepared_bytes=20000);screens=tuple(s.prepare_role(i,c,a,storage='int8') for i in (2,0,1))
        r=s.read_screened_roles(screens,c,a,thresholds=(-1.,-1.,-1.),limits=(1,2,None))
        self.assertEqual(r.stats.roles,(2,0,1));self.assertEqual(tuple(h.page.key for h in r.receipts[0].hits),('a-first',))
        self.assertEqual(tuple(h.page.key for h in r.receipts[1].hits),('a-first','z-last'));self.assertEqual(tuple(h.page.key for h in r.receipts[2].hits),('a-first','z-last'))
        for p,q in zip(screens,r.receipts):
            dense=s.read(c,a,active=(p.role,),threshold=q.threshold,limit=q.limit);self.assertEqual(records(q),records(dense))
        self.assertEqual(r.stats.unique_source_hashes,2)

    def test_batch_validates_all_scopes_and_current_authority(self):
        b,_=make_bank(n=32,zones=4);c=b.pages[0].code;a=activation(b,c);limited=activation(b,c,1);s=PreparedRoleSession(b,max_prepared_bytes=100000);screens=tuple(s.prepare_role(i,c,a) for i in range(3));p=s.prepare_role(1,c,limited)
        with self.assertRaises(ValueError):s.read_screened_roles((screens[0],screens[0]),c,a)
        with self.assertRaises(ValueError):s.read_screened_roles((screens[0],p),c,a)
        with self.assertRaises(ValueError):s.read_screened_roles((screens[0],replace(screens[1])),c,a)
        foreign=PreparedRoleSession(b,max_prepared_bytes=100000).prepare_role(1,c,a)
        with self.assertRaises(ValueError):s.read_screened_roles((screens[0],foreign),c,a)
        with self.assertRaises(ValueError):s.read_screened_roles(screens,c,a,thresholds=(.2,.3))
        with self.assertRaises(ValueError):s.read_screened_roles(screens,c,a,limits=(1,0,1))
        with self.assertRaises(ValueError):s.read_screened_roles(screens,c,a,delta=[.1,.2])
        empty=b.plan(c,[0.]*4,[0.]*4,[.5]*4,1);r=s.read_screened_roles(screens,c,empty);self.assertTrue(all(not x.hits and x.complete_threshold_set for x in r.receipts));self.assertEqual(r.stats.matrix_bytes_read,0)
        good=s.read_screened_roles(screens,c,a);old=b.pages[-1];b._pages[old.key]=replace(old)
        with self.assertRaises(ValueError):s.qualify_results(*good.receipts,activation=a)
        b._pages[old.key]=old;z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.read_screened_roles(screens,c,a)

if __name__=='__main__':unittest.main()
