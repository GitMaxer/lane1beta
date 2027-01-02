import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalReadingSession,LocalPhaseChart,ReadCounts
from .role_screen import PreparedRoleSession
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore


class CarriedStageTests(unittest.TestCase):
    def test_carried_full_and_partial_parity_against_reset(self):
        comparisons=0
        for width,zones in ((256,4),(512,8),(256,8)):
            b,rng=make_bank(seed=8271+zones+width,width=width,n=96,zones=zones);before=b.fingerprint();chart=LocalPhaseChart.gaussian(b.layout,2,seed=723)
            for i in range(8):
                target=b.pages[int(rng.integers(0,len(b.pages)))];c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.1,size=len(v)) for v in target.code.fields])
                for regime in ('uniform','random','target-high'):
                    e=np.ones(zones) if regime=='uniform' else rng.uniform(.25,1,zones) if regime=='random' else np.full(zones,.25)
                    if regime=='target-high':e[target.zone]=1.
                    a=b.plan(c,e,[0.]*zones,[.5]*4,zones,adaptive=False);stages=tuple((z,) for z in a.zones)
                    for active,limit in (((0,1,2),1),((0,1,2),2),((1,2),None),((0,),1)):
                        kw={'chart':chart,'delta':[.1,-.2],'phase_roles':('context',)} if i%2 else {}
                        s=LocalReadingSession(b);f=s.read(c,a,active=active,limit=limit,threshold=.2,**kw)
                        r=s.read_staged(c,a,stages=stages,active=active,limit=limit,threshold=.2,stop_early=False,**kw)
                        reset=s.merge_zones(*(s.read(c,a,zones=z,active=active,limit=limit,threshold=.2,**kw) for z in stages))
                        self.assertEqual(records(f),records(r.receipt));self.assertEqual(records(f),records(reset));self.assertTrue(r.receipt.certified_global_topk)
                        self.assertLessEqual(r.receipt.counts.payload_bytes_read,reset.counts.payload_bytes_read)
                        self.assertLessEqual(r.receipt.counts.query_interactions,reset.counts.query_interactions)
                        for k in ReadCounts.__dataclass_fields__:self.assertEqual(sum(getattr(x.counts,k) for x in r.steps),getattr(r.receipt.counts,k))
                        e=s.read_staged(c,a,stages=stages,active=active,limit=limit,threshold=.2,stop_early=True,**kw)
                        self.assertTrue(e.receipt.certified_global_topk);self.assertEqual(records(e.receipt),records(f))
                        p=s.read_staged(c,a,stages=stages,max_stages=2,active=active,limit=limit,threshold=.2,**kw)
                        scoped=s.read(c,a,zones=p.receipt.zones_read,active=active,limit=limit,threshold=.2,**kw)
                        self.assertEqual(records(p.receipt),records(scoped))
                        if p.receipt.certified_global_topk:self.assertEqual(records(p.receipt),records(f))
                        if not set(p.receipt.zones_read)==set(a.zones):self.assertFalse(p.receipt.complete_threshold_set)
                        s.qualify_results(f,r.receipt,e.receipt,p.receipt);comparisons+=1
            self.assertEqual(before,b.fingerprint())
        self.assertEqual(comparisons,288)

    def test_tied_unseen_lexical_winner_cannot_be_pruned(self):
        rng=np.random.default_rng(991);lay=Layout();c=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);b=NativeKnowledgeCore(2,lay,capacity=2)
        for i,k in enumerate(('z-first-stage','a-second-stage')):
            a=b.plan(c,[float(z==i) for z in range(2)],[0.]*2,[.5]*4,1,adaptive=False)
            self.assertTrue(b.acquire(k,c,a,Event(c.fingerprint,i+1,i,1,1,.95,True)))
        a=b.plan(c,[1.]*2,[0.]*2,[.5]*4,2,adaptive=False);s=LocalReadingSession(b)
        first=s.read_staged(c,a,stages=((0,),(1,)),max_stages=1,limit=1,threshold=-1.)
        self.assertFalse(first.receipt.certified_global_topk);self.assertEqual(first.receipt.hits[0].page.key,'z-first-stage')
        r=s.continue_zones(first.receipt,c,a,zones=(1,));self.assertEqual(r.hits[0].page.key,'a-second-stage')
        self.assertTrue(r.certified_global_topk);self.assertFalse(r.complete_threshold_set);self.assertFalse(r.complete_local_threshold_set)
        q=s.read_staged(c,a,stages=((0,),(1,)),limit=1,threshold=-1.)
        self.assertEqual(records(r),records(q.receipt));self.assertFalse(q.stopped_early)

    def test_zone_rank_bound_skips_entire_dominated_payload(self):
        b,_=make_bank(n=48,zones=4);p=b.pages[0];c=p.code;e=np.full(4,.25);e[p.zone]=1.;a=b.plan(c,e,[0.]*4,[.5]*4,4,adaptive=False)
        s=LocalReadingSession(b);r=s.read_staged(c,a,stages=tuple((z,) for z in a.zones),limit=1,threshold=.2,stop_early=False)
        f=s.read(c,a,limit=1,threshold=.2)
        self.assertEqual(records(r.receipt),records(f));self.assertTrue(r.steps[0].certified_global_topk)
        self.assertTrue(all(x.counts.payload_bytes_read==0 for x in r.steps[1:]));self.assertTrue(all(x.counts.rank_pruned>0 for x in r.steps[1:]))
        self.assertEqual(r.receipt.counts.metadata_pages,len(b.pages));self.assertFalse(r.receipt.complete_threshold_set)
        stop=s.read_staged(c,a,stages=tuple((z,) for z in a.zones),limit=1,threshold=.2)
        self.assertTrue(stop.stopped_early);self.assertEqual(len(stop.steps),1);self.assertEqual(records(stop.receipt),records(f))

    def test_activation_pin_and_phase_mismatch_refuse_external_continue(self):
        b,_=make_bank(n=24,zones=4);c=b.pages[0].code;a=b.plan(c,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False);chart=LocalPhaseChart.gaussian(b.layout,2,seed=123)
        s=LocalReadingSession(b);r=s.read(c,a,zones=a.zones[:1],chart=chart,delta=[.1,.2],limit=2)
        with self.assertRaises(ValueError):s.continue_zones(r,c,a,zones=a.zones[1:])
        with self.assertRaises(ValueError):s.continue_zones(r,c,a,zones=a.zones[1:],chart=chart,delta=[.1,.3])
        different=b.plan(c,[1.]*4,[.3]*4,[.5]*4,4,adaptive=False)
        self.assertEqual(a.zones,different.zones);self.assertEqual(a.weights,different.weights)
        self.assertIs(s.qualify_result(r,activation=a),r)
        with self.assertRaises(ValueError):s.qualify_result(r,activation=different)
        with self.assertRaises(ValueError):s.continue_zones(r,c,different,zones=a.zones[1:],chart=chart,delta=[.1,.2])
        with self.assertRaises(ValueError):s.continue_zones(replace(r),c,a,zones=a.zones[1:],chart=chart,delta=[.1,.2])
        with self.assertRaises(ValueError):s.continue_zones(r,c,a,zones=a.zones[:1],chart=chart,delta=[.1,.2])
        with self.assertRaises(ValueError):s.read_staged(c,a,stages=((a.zones[0],),(a.zones[0],)))
        d=s.continue_zones(r,c,a,zones=a.zones[1:],chart=chart,delta=[.1,.2]);f=s.read(c,a,limit=2,chart=chart,delta=[.1,.2])
        self.assertEqual(records(d),records(f));self.assertIs(s.qualify_result(d),d)
        z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.continue_zones(r,c,a,zones=a.zones[1:],chart=chart,delta=[.1,.2])

    def test_screened_role_receipt_can_supply_incumbent(self):
        b,_=make_bank(n=32,zones=4);c=b.pages[3].code;a=activation(b,c);s=PreparedRoleSession(b,max_prepared_bytes=20000)
        screen=s.prepare_role(0,c,a,zones=a.zones[:2]);prior=s.read_screened(screen,c,a,zones=a.zones[:2],limit=2,threshold=-1).receipt
        r=s.continue_zones(prior,c,a,zones=a.zones[2:]);d=s.read(c,a,active=(0,),limit=2,threshold=-1)
        self.assertEqual(records(r),records(d));self.assertEqual(r.active_roles,(0,));self.assertTrue(r.certified_global_topk)

if __name__=='__main__':unittest.main()
