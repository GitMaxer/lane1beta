import unittest
import numpy as np
from .reading import code_from64, LocalPhaseChart, LocalReadingSession
from ziwago.memory.native_knowledge_core import Event, HarmonicCode, Layout, NativeKnowledgeCore, ROLES


from .fixtures import make_bank, activation, records


class ReadingTests(unittest.TestCase):
    def test_native_parity_all_roles_and_widths(self):
        for width,roles in ((256,(24,24,16)),(512,(16,32,16))):
            b,rng=make_bank(width=width,roles=roles);before=b.fingerprint()
            s=LocalReadingSession(b)
            for i in range(16):
                c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[i].code.fields])
                h=code_from64(np.concatenate(c.fields),b.layout)
                self.assertEqual(h.fingerprint,c.fingerprint)
                a=activation(b,c,2+(i%3))
                for active in ((0,1,2),(1,0),(2,)):
                    for threshold in (-.15,.35):
                        p=s.read(c,a,active=active,limit=3,threshold=threshold)
                        d=s.read(c,a,active=active,limit=3,threshold=threshold,progressive=False)
                        stock,_=b.recall(c,a,active=active,limit=3,threshold=threshold)
                        self.assertEqual(records(p),records(d))
                        self.assertEqual(tuple((h.page.key,h.fields,h.interactions,h.score,h.zap_weight) for h in p.hits),
                                         tuple((h.page.key,h.fields,h.interactions,h.score,h.weight) for h in stock))
            self.assertEqual(before,b.fingerprint())

    def test_fpe_norm_composition_and_locality(self):
        b,_=make_bank(n=8);c=b.pages[0].code;chart=LocalPhaseChart.gaussian(b.layout,3)
        z=chart.orient(c,[0,0,0]);self.assertIs(z,c)
        a=chart.orient(c,[.4,-.3,.7],('relation',))
        r=chart.orient(a,[-.4,.3,-.7],('relation',))
        for i in (0,2): self.assertEqual(c.fields[i].tobytes(),a.fields[i].tobytes())
        np.testing.assert_allclose(r.fields[1],c.fields[1],atol=8e-8,rtol=0)
        k=chart.orient(chart.orient(c,[.1,.2,.3]),[-.4,.2,.1])
        l=chart.orient(c,[-.3,.4,.4])
        np.testing.assert_allclose(np.concatenate(k.fields),np.concatenate(l.fields),atol=8e-8,rtol=0)
        for f in a.fields:self.assertAlmostEqual(float(np.linalg.norm(f)),1.,places=6)
        with self.assertRaises(ValueError):chart.orient(c,[1,2,np.nan])
        self.assertFalse(chart.spectra[0].flags.writeable)

    def test_fpe_keeps_zap_original_and_recovers_known_shift(self):
        b,_=make_bank(n=24);before=b.fingerprint();c=b.pages[3].code;chart=LocalPhaseChart.gaussian(b.layout,2,seed=723)
        original=chart.orient(c,[-1.,-.8]); a=activation(b,original)
        s=LocalReadingSession(b)
        p=s.read(original,a,chart=chart,delta=[1.,.8],limit=3,threshold=.2)
        d=s.read(original,a,chart=chart,delta=[1.,.8],limit=3,threshold=.2,progressive=False)
        self.assertEqual(records(p),records(d));self.assertEqual(p.hits[0].page.key,b.pages[3].key)
        self.assertEqual(a.source,p.origin_sha);self.assertEqual(a.zones,p.activation_zones);self.assertEqual(a.weights,p.activation_weights)
        self.assertNotEqual(p.oriented_sha,p.origin_sha);self.assertEqual(before,b.fingerprint())
        with self.assertRaises(ValueError): s.read(c,a)

    def test_threshold_intersection_and_topk_unknown(self):
        b,_=make_bank(n=24);s=LocalReadingSession(b);c=b.pages[0].code;a=activation(b,c)
        p=s.read(c,a,active=(0,),limit=None,threshold=.1)
        q=s.read(c,a,active=(1,2),limit=None,threshold=.1)
        i=s.intersection(p,q);self.assertTrue(i.complete)
        self.assertEqual(set(i.sources),set(h.source for h in p.hits)&set(h.source for h in q.hits))
        x=s.read(c,a,limit=1,threshold=-1.);j=s.intersection(x,p)
        self.assertFalse(j.complete);self.assertTrue(j.discarded_are_unknown)
        with self.assertRaises(ValueError):LocalReadingSession(b).intersection(p,q)

    def test_stale_session_and_foreign_activation(self):
        b,_=make_bank(n=12);s=LocalReadingSession(b);c=b.pages[0].code;a=activation(b,c)
        old=s.read(c,a)
        foreign,_=make_bank(n=12)
        with self.assertRaises(ValueError):s.read(c,activation(foreign,c))
        z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.read(c,a)
        with self.assertRaises(ValueError):s.intersection(old,old)

    def test_ties_and_budget_exactness(self):
        b,_=make_bank(n=12,zones=1);c=b.pages[0].code;a=activation(b,c)
        # Two identical source pages with equal ranking, tie ordered by key.
        self.assertTrue(b.acquire('a-first',c,a,Event(c.fingerprint,99,0,1,1,.9,True)))
        s=LocalReadingSession(b);a=activation(b,c)
        p=s.read(c,a,limit=1,threshold=-1.);d=s.read(c,a,limit=1,threshold=-1.,progressive=False)
        self.assertEqual(records(p),records(d));self.assertEqual(p.hits[0].page.key,'a-first')
        self.assertLessEqual(p.counts.interaction_blocks_read,d.counts.interaction_blocks_read)
        self.assertGreaterEqual(p.counts.source_fingerprint_bytes,b.layout.width*4)

    def test_staged_zones_and_adaptive_refinement(self):
        from dataclasses import replace
        b,_=make_bank(n=96);c=b.pages[7].code;a=activation(b,c);s=LocalReadingSession(b)
        fixed=s.read(c,a,threshold=-.1,limit=3)
        adaptive=s.read(c,a,threshold=-.1,limit=3,adaptive_order=True)
        self.assertEqual(records(fixed),records(adaptive))
        x,y=a.zones[:2],a.zones[2:]
        one=s.read(c,a,zones=x,threshold=-.1,limit=3)
        two=s.read(c,a,zones=y,threshold=-.1,limit=3)
        self.assertFalse(one.complete_threshold_set);self.assertEqual(one.zones_read,x)
        joined=s.merge_zones(one,two)
        self.assertTrue(joined.certified_global_topk);self.assertEqual(records(joined),records(fixed))
        self.assertEqual(joined.counts.metadata_pages,len(b.pages))
        with self.assertRaises(ValueError):s.merge_zones(one,one)
        with self.assertRaises(ValueError):s.merge_zones(replace(one),two)
        with self.assertRaises(ValueError):s.read(c,a,zones=[999])
        other=s.read(c,a,zones=y,threshold=.2,limit=3)
        with self.assertRaises(ValueError):s.merge_zones(one,other)
        allx=s.read(c,a,zones=x,threshold=-1,limit=None)
        ally=s.read(c,a,zones=y,threshold=-1,limit=None)
        j=s.merge_zones(allx,ally)
        self.assertTrue(j.complete_threshold_set);self.assertEqual(len(j.hits),len(b.pages))
        self.assertEqual(records(j),records(s.read(c,a,threshold=-1,limit=None)))

    def test_public_result_qualification_checks_live_authority(self):
        from dataclasses import replace
        b,_=make_bank(n=12);c=b.pages[0].code;s=LocalReadingSession(b);a=activation(b,c)
        r=s.read(c,a,limit=1,threshold=-1);before=b.fingerprint()
        self.assertIs(s.qualify_result(r),r);self.assertEqual(before,b.fingerprint())
        with self.assertRaises(ValueError):s.qualify_result(replace(r))
        with self.assertRaises(ValueError):LocalReadingSession(b).qualify_result(r)
        # Deliberate out-of-contract private substitution to model corrupted
        # authority state without a revision increment; never a production write.
        not_hit=next(p for p in b.pages if p.key!=r.hits[0].page.key)
        b._pages[not_hit.key]=replace(not_hit)
        with self.assertRaises(ValueError):s.qualify_result(r)
        b._pages[not_hit.key]=not_hit
        z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.qualify_result(r)

    def test_batch_qualification_one_authority_read_and_fail_closed(self):
        from dataclasses import replace
        class CountingBank(NativeKnowledgeCore):
            calls=0
            @property
            def pages(self):
                self.calls+=1
                return super().pages
        b,_=make_bank(n=12,bank_type=CountingBank);c=b.pages[0].code;s=LocalReadingSession(b);a=activation(b,c)
        roles=[s.read(c,a,active=(i,),limit=1,threshold=-1) for i in range(3)]
        before=b.calls
        self.assertEqual(tuple(s.qualify_result(r) for r in roles),tuple(roles))
        self.assertEqual(b.calls-before,3)
        before=b.calls;self.assertEqual(s.qualify_results(*roles),tuple(roles));self.assertEqual(b.calls-before,1)
        with self.assertRaises(ValueError):s.qualify_results()
        with self.assertRaises(ValueError):s.qualify_results(roles[0],replace(roles[1]),roles[2])
        stranger=LocalReadingSession(b).read(c,a,active=(1,))
        with self.assertRaises(ValueError):s.qualify_results(roles[0],stranger)
        not_hit=next(p for p in b.pages if p.key not in {h.page.key for r in roles for h in r.hits})
        b._pages[not_hit.key]=replace(not_hit)
        with self.assertRaises(ValueError):s.qualify_results(*roles)
        b._pages[not_hit.key]=not_hit
        z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.qualify_results(*roles)

    def test_empty_admission_and_invalid_input(self):
        b,_=make_bank(n=8);c=b.pages[0].code;s=LocalReadingSession(b)
        a=b.plan(c,[0.]*b.zones,[0.]*b.zones,[.5]*4,1)
        p=s.read(c,a);self.assertFalse(p.hits);self.assertEqual(p.counts.payload_bytes_read,0)
        for kw in ({'active':()},{'active':(0,0)},{'limit':0},{'threshold':1.5},{'delta':[1,1]}):
            with self.assertRaises(ValueError):s.read(c,a,**kw)
        with self.assertRaises(ValueError):code_from64(np.zeros(64),b.layout)

if __name__=='__main__': unittest.main()
