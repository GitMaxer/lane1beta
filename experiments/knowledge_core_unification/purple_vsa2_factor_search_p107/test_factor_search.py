import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import HOME,world,record
from ..hkb.content_bound import bounded_search
from ..hkb.lattice import Field
from ..hkb.joint import factual
from ..hkb.superposition import Memory,_probe
from ..hkb.sealed_read import SealedMemory
from .factor_search import FactorIndex,search,score_error


class ScreenTests(unittest.TestCase):
    def parity(self,seal,index,cue,**kw):
        ref=bounded_search(seal,HOME,"sense","agent","patient",cue,**kw)
        out=search(seal,index,HOME,"sense","agent","patient",cue,**kw)
        self.assertEqual(replace(out.result,decoded_pages=ref.result.decoded_pages),ref.result)
        return out

    def test_exact_top_k_margin_and_budget(self):
        for seed in (9841,9851,9863):
            for d in (256,512):
                w=world(seed,96);m=Memory.acquire(w.body,("sense",),width=d,seed=seed)
                seal=SealedMemory(m);index=FactorIndex.compile(seal)
                cue=factual(w.body,_probe(m.pages[0].slots[0].key)).paired
                for kw in ({},{"top_k":1},{"top_k":16},{"min_coverage":1.},
                           {"min_margin":1.},{"max_score":0.},{"max_pages":1},
                           {"level_weight":0.},{"level_weight":1.}):
                    self.parity(seal,index,cue,**kw)
                self.parity(seal,index,Field(cue.rows[:-1]))
                self.parity(seal,index,Field(tuple((i,lev,tuple(.9*np.array(p)+.1/3))
                                                  for i,lev,p in cue.rows)))

    def test_duplicate_tie_corrupt_factor_fallback_and_refresh(self):
        w=world(9851,48,reserved=("dupe-address",))
        key=(*HOME,"sense","agent","held-0","patient")
        cue=factual(w.body,_probe(key)).paired
        m=Memory.acquire(w.body,("sense",));seal=SealedMemory(m);index=FactorIndex.compile(seal)
        p=record(w.body,"dup","dupe-address",w.states["held-0"])
        self.assertEqual(search(seal,index,HOME,"sense","agent","patient",cue).result.status,"stale")
        updated=m.refresh();reseal=seal.reseal(updated)
        fresh=FactorIndex.compile(reseal,index)
        out=self.parity(reseal,fresh,cue,top_k=1)
        self.assertEqual(out.result.status,"ambiguous")
        corrupt=FactorIndex(tuple((k,replace(plan,lower=bytes(len(plan.lower)))) for k,plan in fresh.plans))
        self.parity(reseal,corrupt,cue,top_k=1)
        self.assertGreater(score_error(512),score_error(256))


class BoundaryTests(unittest.TestCase):
    def test_exact_thresholds_and_tie_boundary(self):
        w=world(9863,96);m=Memory.acquire(w.body,("sense",),width=256,seed=9863)
        seal=SealedMemory(m);idx=FactorIndex.compile(seal)
        q=factual(w.body,_probe(m.pages[-1].slots[-1].key)).paired
        base=bounded_search(seal,HOME,"sense","agent","patient",q,top_k=4).result
        self.assertGreaterEqual(len(base.hits),2)
        margin=base.hits[1].distance-base.hits[0].distance
        for eps in (-1e-12,0.,1e-12):
            kwargs=dict(top_k=1,min_margin=max(0.,min(1.,margin+eps)),
                        max_score=max(0.,min(1.,base.hits[0].distance+eps)))
            ref=bounded_search(seal,HOME,"sense","agent","patient",q,**kwargs).result
            out=search(seal,idx,HOME,"sense","agent","patient",q,**kwargs).result
            self.assertEqual(replace(out,decoded_pages=ref.decoded_pages),ref)

if __name__=="__main__":unittest.main()
