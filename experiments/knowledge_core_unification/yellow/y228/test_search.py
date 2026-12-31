import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,report,HOME,ROLES
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import search as stock,distance
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from .search import search,compile_plans,score_bound


def cue(state):return Field(tuple((i,(i*7+1)%64,p) for i,p in sorted(state.items())))


def compare(a,b):
    return replace(a,decoded_pages=0)==replace(b,decoded_pages=0)


def calls(m,c,**kwargs):return stock(m,HOME,'sense',*ROLES,c,**kwargs)


class SearchTests(unittest.TestCase):
    def test_exact_ranking_fresh_soft_and_noisy(self):
        for seed in (10037,10039):
            w=world(seed,36);rng=np.random.default_rng(seed+731)
            for width in (256,512):
                m=Memory.acquire(w.body,('sense',),width=width,seed=seed);s=SealedMemory(m);p=compile_plans(s)
                for state in list(w.states.values())[:6]:
                    for c in (cue(state),cue({i:tuple(.7*np.array(v)+.3*rng.dirichlet(np.ones(3))) for i,v in state.items()})):
                        for k,margin in ((1,0),(4,.01),(8,.12)):
                            r=search(s,p,HOME,'sense',*ROLES,c,top_k=k,min_margin=margin)
                            kwargs=dict(top_k=k,min_margin=margin)
                            self.assertTrue(compare(r.result,calls(m,c,**kwargs)))
                            self.assertTrue(compare(r.result,bounded_search(s,HOME,'sense',*ROLES,c,**kwargs).result))
                            self.assertFalse(r.result.execution_permitted)

    def test_exact_ties_same_content_multiple_pages(self):
        w=world(10061,36);old=w.states['held-0']
        # Revise a different identity to exactly the same state on both sources.
        for g in ('red','blue'):w.body.write(report('obs-held-35',g,'held-35',old,1), expected_prior=0)
        m=Memory.acquire(w.body,('sense',),seed=10061);s=SealedMemory(m);p=compile_plans(s);c=cue(old)
        for k in (1,2,4):
            r=search(s,p,HOME,'sense',*ROLES,c,top_k=k,min_margin=0,max_score=1)
            self.assertTrue(compare(r.result,calls(m,c,top_k=k,min_margin=0,max_score=1)))
            self.assertGreaterEqual(r.result.tied,2);self.assertEqual(r.result.status,'ambiguous');self.assertIsNone(r.result.candidate)
            self.assertGreaterEqual(r.refined_pages,2)

    def test_invalid_plan_and_stale_generation(self):
        w=world(10067,24);m=Memory.acquire(w.body,('sense',),seed=10067);s=SealedMemory(m);p=compile_plans(s);c=cue(w.states['held-0'])
        corrupt=tuple(replace(x,payload=bytes(len(x.payload))) if x else x for x in p)
        r=search(s,corrupt,HOME,'sense',*ROLES,c,max_score=1)
        self.assertTrue(compare(r.result,calls(m,c,max_score=1)));self.assertGreater(r.rejected_plans,0)
        w.body.revoke(w.receipts['held-0'][0]);self.assertEqual(search(s,p,HOME,'sense',*ROLES,c).result.status,'stale')
        new=m.refresh();sn=s.reseal(new);pn=compile_plans(sn)
        self.assertTrue(compare(search(sn,pn,HOME,'sense',*ROLES,c).result,calls(new,c)))

    def test_bounds_no_overlap_and_budget(self):
        w=world(10069,24);m=Memory.acquire(w.body,('sense',));s=SealedMemory(m);p=compile_plans(s)
        opaque=Field(((0,12,(0.,1.,0.)),));empty=Field(())
        for c in (opaque,empty,cue(w.states['held-0'])):
            for kwargs in ({'max_pages':1},{'max_score':0.},{'min_coverage':1.}):
                r=search(s,p,HOME,'sense',*ROLES,c,**kwargs)
                self.assertTrue(compare(r.result,calls(m,c,**kwargs)))
        self.assertEqual(search(s,p,('lab','west',7),'sense',*ROLES,opaque).result.status,'unknown')

if __name__=='__main__':unittest.main()
