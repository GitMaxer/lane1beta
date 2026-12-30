import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,HOME
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import search,distance

class ContentSearchTests(unittest.TestCase):
    def call(self,m,cue,**kw):
        return search(m,HOME,"sense","agent","patient",cue,**kw)
    def test_equal_flat_ranking_and_unknown_identity(self):
        for width in (256,512):
            w=world(9719,48);m=Memory.acquire(w.body,("sense",),width=width)
            for who in list(w.states)[:12]:
                key=(*HOME,"sense","agent",who,"patient")
                cue=factual(w.body,_probe(key)).paired
                r=self.call(m,cue,top_k=16)
                self.assertEqual(r.status,"candidate_only")
                self.assertEqual(r.candidate,key);self.assertFalse(r.execution_permitted)
                flat=[]
                for idx in w.states:
                    k=(*HOME,"sense","agent",idx,"patient")
                    f=factual(w.body,_probe(k)).paired
                    d,c,n=distance(cue,f)
                    if c>=.5:flat.append((d,-c,k))
                flat.sort()
                self.assertEqual([x.address for x in r.hits],[x[2] for x in flat[:16]])
                np.testing.assert_allclose([x.distance for x in r.hits],[x[0] for x in flat[:16]],atol=1e-10,rtol=0)
    def test_tie_budget_revocation_and_scope(self):
        w=world(9721,48,reserved=("duplicate",));who="held-0"
        key=(*HOME,"sense","agent",who,"patient")
        cue=factual(w.body,_probe(key)).paired
        m=Memory.acquire(w.body,("sense",))
        self.assertGreater(len(m.pages),1)
        self.assertEqual(self.call(m,Field(())).status,"unknown_cue")
        self.assertEqual(self.call(m,cue,max_pages=1).status,"budget")
        self.assertEqual(search(m,("other",HOME[1],HOME[2]),"sense","agent","patient",cue).status,"unknown")
        pins=record(w.body,"dup","duplicate",w.states[who])
        self.assertEqual(self.call(m,cue).status,"stale")
        m=m.refresh();r=self.call(m,cue,top_k=1)
        self.assertEqual(r.status,"ambiguous");self.assertIsNone(r.candidate);self.assertGreaterEqual(r.tied,2)
        w.body.revoke(pins[0]);m=m.refresh()
        self.assertEqual(self.call(m,cue).candidate,key)
