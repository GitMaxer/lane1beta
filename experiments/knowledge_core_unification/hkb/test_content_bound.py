import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,HOME
from experiments.knowledge_core_unification.hkb.content_search import search
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe

class ContentBoundTests(unittest.TestCase):
    def parity(self,m,seal,cue,**kw):
        base=search(m,HOME,"sense","agent","patient",cue,**kw)
        cand=bounded_search(seal,HOME,"sense","agent","patient",cue,**kw)
        self.assertEqual(replace(cand.result,decoded_pages=base.decoded_pages),base)
        return cand
    def test_exact_sparse_rank_and_pruning(self):
        w=world(9719,192);m=Memory.acquire(w.body,("sense",));seal=SealedMemory(m)
        key=m.pages[0].slots[0].key;cue=factual(w.body,_probe(key)).paired
        out=self.parity(m,seal,cue,top_k=4);self.assertGreater(out.pruned_pages,0)
        for k in (1,16):self.parity(m,seal,cue,top_k=k,min_coverage=.75,min_margin=.02)
        self.parity(m,seal,Field(cue.rows[:-1]),top_k=4)
        self.parity(m,seal,Field(tuple((i,lev,tuple(.9*np.array(p)+.1/3)) for i,lev,p in cue.rows)))
    def test_budget_and_duplicate_ties(self):
        w=world(9721,48,reserved=("duplicate",));who="held-0"
        key=(*HOME,"sense","agent",who,"patient");cue=factual(w.body,_probe(key)).paired
        m=Memory.acquire(w.body,("sense",));seal=SealedMemory(m)
        for kw in ({"max_pages":1},{"min_margin":1.},{"min_coverage":1.},{"max_score":0.},{"level_weight":0.},{"level_weight":1.}):self.parity(m,seal,cue,**kw)
        pins=record(w.body,"dup","duplicate",w.states[who])
        self.assertEqual(bounded_search(seal,HOME,"sense","agent","patient",cue).result.status,"stale")
        m=m.refresh();seal=seal.reseal(m)
        tied=self.parity(m,seal,cue,top_k=1).result
        self.assertEqual(tied.status,"ambiguous");self.assertGreaterEqual(tied.tied,2)
        w.body.revoke(pins[0]);m=m.refresh();seal=seal.reseal(m);self.parity(m,seal,cue,top_k=1)
