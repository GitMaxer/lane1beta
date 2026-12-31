import unittest
import numpy as np
from .revision_intervention import Pair,Owner
from .intervention_geometry import Observation

class RevisionTest(unittest.TestCase):
    def setUp(self):
        self.z=tuple([0.]*256);a=list(self.z);a[0]=1.;self.a=tuple(a);b=list(self.z);b[1]=1.;self.b=tuple(b);c=list(self.z);c[2]=1.;self.c=tuple(c)
    def pairs(self,p,v):return [Pair(f'{p}-{i}',self.z,v) for i in range(3)]
    def obs(self,p,k,v):return [Observation(f'{p}-{i}',(k,),self.z,v) for i in range(3)]
    def build(self):
        o=Owner(256);o=o.acquire(self.pairs('af',self.a)+self.pairs('bf',self.b),self.pairs('ac',self.a)+self.pairs('bc',self.b),expected_digest=o.digest())
        for k,v in ((7,self.a),(8,self.b)):
            o=o.bind((k,),self.obs(f'f{k}',k,v),self.obs(f'c{k}',k,v),expected_digest=o.digest())
        return o
    def test_exact_local_correction_and_expand(self):
        o=self.build();p=o.digest();b=o.predict(((8,),),expected_digest=p)
        n=o.bind((7,),self.obs('f7new',7,tuple(-x for x in self.a)),self.obs('c7new',7,tuple(-x for x in self.a)),expected_digest=p,correction=True)
        self.assertEqual(n.predict(((8,),),expected_digest=n.digest()),b)
        self.assertEqual(n.predict(((7,),),expected_digest=n.digest()).vector,tuple(-x for x in self.a));self.assertEqual(n.predict(((7,),),expected_digest=p).status,'foreign_generation')
        w=n.acquire(self.pairs('cf',self.c),self.pairs('cc',self.c),expected_digest=n.digest())
        w=w.bind((9,),self.obs('f9',9,self.c),self.obs('c9',9,self.c),expected_digest=w.digest())
        self.assertEqual(w.predict(((8,),),expected_digest=w.digest()),b);self.assertEqual(w.predict(((9,),),expected_digest=w.digest()).vector,self.c)
    def test_revocation_dependency(self):
        o=self.build();b=o.predict(((8,),),expected_digest=o.digest());n=o.revoke('af-0',expected_digest=o.digest())
        self.assertEqual(n.predict(((7,),),expected_digest=n.digest()).status,'unknown');self.assertEqual(n.predict(((8,),),expected_digest=n.digest()),b)
        w=n.revoke('f8-0',expected_digest=n.digest());self.assertEqual(w.predict(((8,),),expected_digest=w.digest()).status,'unknown')
    def test_conflict_and_reuse(self):
        o=self.build();p=o.digest()
        with self.assertRaises(ValueError):o.bind((7,),self.obs('f7',7,self.a),self.obs('other',7,self.a),expected_digest=p,correction=True)
        n=o.bind((7,),self.obs('f7bad',7,self.a),self.obs('c7bad',7,self.b),expected_digest=p,correction=True)
        self.assertEqual(n.predict(((7,),),expected_digest=n.digest()).status,'unknown');self.assertEqual(o.digest(),p)
        with self.assertRaises(ValueError):n.revoke('af-0',expected_digest=p)
