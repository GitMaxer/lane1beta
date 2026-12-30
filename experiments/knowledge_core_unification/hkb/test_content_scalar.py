import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,HOME
from experiments.knowledge_core_unification.hkb.content_search import search,distance
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry,scalar_bound
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.lattice import Field

class ScalarContentTests(unittest.TestCase):
    def test_dense_near_tie_bound_and_rank(self):
        for seed in (9781,9787,9791):
            w=world(seed,48);rng=np.random.default_rng(seed+100)
            base={i:tuple(map(float,rng.dirichlet(np.ones(3)))) for i in (8,9,17,27)}
            for who in w.states:
                if who in ("held-0","held-9"):
                    state={i:tuple(np.array(p)+(np.array([1.,-1.,0.])*1e-10 if who=="held-9" else 0)) for i,p in base.items()}
                else:state={i:tuple(map(float,rng.dirichlet(np.ones(3)*.07))) for i in (8,9,17,27)}
                record(w.body,"obs-"+who,who,state,1)
            for width in (256,512):
                m=Memory.acquire(w.body,("sense",),width=width);seal=SealedMemory(m);geo=SearchGeometry(seal)
                cue=factual(w.body,_probe((*HOME,"sense","agent","held-0","patient"))).paired
                for field in (cue,Field(cue.rows[:-1])):
                    for weight in (0.,.5,1.):
                        args=(HOME,"sense","agent","patient",field)
                        exact=search(m,*args,top_k=1,min_margin=0.,level_weight=weight)
                        got=bounded_search(seal,*args,geometry=geo,top_k=1,min_margin=0.,level_weight=weight)
                        self.assertEqual(replace(got.result,decoded_pages=exact.decoded_pages),exact)
                        self.assertEqual(got.result.status,"ambiguous")
                        for i,page in enumerate(m.pages):
                            decoded=page.unbind(m.seed)
                            cert=scalar_bound(page,page.slots,field,weight,m.seed,geo._bounds[i])
                            self.assertIsNotNone(cert)
                            minimum=min(distance(field,decoded[s.key],weight)[0] for s in page.slots)
                            self.assertLessEqual(cert[0],minimum+1e-12)
