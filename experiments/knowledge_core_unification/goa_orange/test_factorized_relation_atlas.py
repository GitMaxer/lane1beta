import unittest
import numpy as np
from .factorized_relation_atlas import ObservedEndpoint,FactorizedAtlas,DenseAtlas,ExemplarAtlas,StaticEndpointAtlas
from hashlib import sha256

def rec(u,c,x):return ObservedEndpoint(u,c,sha256(f's:{u}:{c}'.encode()).hexdigest(),sha256(f't:{u}:{c}:{x}'.encode()).hexdigest(),tuple(x))

class FactorizedRelationTests(unittest.TestCase):
    def test_exact_paired_mean_reversal_and_missingness(self):
        r=[rec(0,'A',(1.,.1)),rec(0,'B',(3.,.2)),rec(1,'A',(100.,.3)),rec(2,'B',(9.,.4)),rec(2,'C',(2.,.5)),rec(0,'C',(4.,.6))]
        f=FactorizedAtlas(r);d=DenseAtlas(r);e=ExemplarAtlas(r);s=StaticEndpointAtlas(r)
        self.assertEqual(f.query('A','B'),d.query('A','B'));self.assertEqual(f.query('A','B'),e.query('A','B'));self.assertEqual(f.query('A','B').actors,(0,));self.assertEqual(f.query('A','B').displacement,(2.,.1))
        self.assertEqual(f.query('B','A').displacement,(-2.,-.1));self.assertEqual(f.query('B','A').evidence[0][1],f.query('A','B').evidence[0][2]);self.assertNotEqual(s.query('A','B').displacement,f.query('A','B').displacement)
        self.assertEqual(s.query('A','B').status,'unmatched_endpoint_estimate')
    def test_exact_value_revision_locality_and_old_digest(self):
        r=[rec(u,c,(float(u+i),.1*i))for u in range(6)for i,c in enumerate('ABC')];f=FactorizedAtlas(r);old=f.query('B','C');before=f.query('A','B')
        q=r[0];new=rec(q.actor,q.context,(q.coordinate[0]+.125,1e-22));z=f.revise_value(q,new);self.assertEqual(z['changed_sum_slots'],1);self.assertNotEqual(f.query('A','B'),before);self.assertEqual(f.query('B','C'),old)
        rr=[new if v==q else v for v in r];d=DenseAtlas(rr)
        for a,b in (('A','B'),('A','C'),('B','C')):self.assertEqual(f.query(a,b),d.query(a,b))
        with self.assertRaises(ValueError):f.revise_value(q,new)
    def test_exact_all_pairs_random_and_budget(self):
        rng=np.random.default_rng(42);r=[rec(u,c,tuple(rng.normal(size=8)))for u in range(23)for c in 'ABCDEFG'if rng.random()>.25];f=FactorizedAtlas(r,min_groups=3);d=DenseAtlas(r,min_groups=3);e=ExemplarAtlas(r,min_groups=3)
        for a in f.contexts:
            for b in f.contexts:
                if a!=b:self.assertEqual(f.query(a,b),d.query(a,b));self.assertEqual(f.query(a,b),e.query(a,b))
        small=DenseAtlas(r,min_groups=3,budget=f.model_bytes//2);self.assertLessEqual(small.model_bytes,f.model_bytes//2)
    def test_insufficient_shared_refuses(self):
        r=[rec(0,'A',(1.,)),rec(1,'B',(2.,)),rec(2,'C',(3.,))];f=FactorizedAtlas(r,min_groups=1);self.assertEqual(f.query('A','B').status,'insufficient_shared_actors')
    def test_strong_incremental_dense_sum_and_forged_old(self):
        from .factorized_relation_atlas import DenseSumAtlas
        r=[rec(u,c,(float(u+i),.1*i))for u in range(6)for i,c in enumerate('ABCDE')];f=FactorizedAtlas(r);d=DenseSumAtlas(r);old=r[0];new=rec(old.actor,old.context,(old.coordinate[0]+.125,1e-22));a=f.revise_value(old,new);b=d.revise_value(old,new)
        self.assertEqual(a['changed_sum_slots'],1);self.assertEqual(b['changed_sum_slots'],4)
        for x in f.contexts:
            for y in f.contexts:
                if x!=y:self.assertEqual(f.query(x,y),d.query(x,y))
        forged=rec(new.actor,new.context,(9.,9.));object.__setattr__(forged,'binding_sha',new.binding_sha)
        with self.assertRaises(ValueError):f.revise_value(forged,new)
        with self.assertRaises(ValueError):d.revise_value(forged,new)
    def test_hybrid_exact_sparse_exemplars_and_revision(self):
        from .factorized_relation_atlas import HybridMaskedAtlas
        rng=np.random.default_rng(42);r=[rec(u,c,tuple(rng.normal(size=8)))for u in range(10)for i,c in enumerate('ABCDE')if not(u==0 and c=='C')];h=HybridMaskedAtlas(r);f=FactorizedAtlas(r);self.assertGreater(len(h.raw),0);self.assertGreater(len(h.sums),0);self.assertLess(h.model_bytes,f.model_bytes)
        for a in h.contexts:
            for b in h.contexts:
                if a!=b:self.assertEqual(h.query(a,b),f.query(a,b))
        old=r[0];coords=list(old.coordinate);coords[0]+=.125;coords[1]=1e-22;new=rec(old.actor,old.context,tuple(coords));h.revise_value(old,new);f.revise_value(old,new)
        for a in h.contexts:
            for b in h.contexts:
                if a!=b:self.assertEqual(h.query(a,b),f.query(a,b))
    def test_explicit_adaptive_storage_and_revisable_choice(self):
        from .factorized_relation_atlas import select_minimum_storage
        rng=np.random.default_rng(42);r=[rec(u,c,tuple(rng.normal(size=8)))for u in range(10)for c in 'ABCDE'];a=select_minimum_storage(r,mutable=False);b=select_minimum_storage(r,mutable=True)
        self.assertEqual(a.model.model_bytes,min(v for _,v in a.candidate_bytes));self.assertEqual(b.model.model_bytes,min(v for _,v in b.candidate_bytes));self.assertNotEqual(b.kind,'dense')
        for x in 'ABCDE':
            for y in 'ABCDE':
                if x!=y:self.assertEqual(a.model.query(x,y),b.model.query(x,y))
