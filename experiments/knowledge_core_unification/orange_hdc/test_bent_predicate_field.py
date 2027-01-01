import unittest,numpy as np
from bent_predicate_field import PredicateField
class BentPredicates(unittest.TestCase):
    def test_exact_conjunction_damage_and_refusal(self):
        roles=tuple('f'+str(i) for i in range(24));r=np.random.default_rng(122);x=r.integers(0,8,(100,24))
        for g in (1,4):
            b=PredicateField(122,roles,4096,g,8);z=b.encode(x)
            p=(('f0',2,False),('f7',3,True))
            expected=(x[:,0]==2)&(x[:,7]!=3)
            np.testing.assert_array_equal(b.filter(z,p),expected)
            z[:,0,:8]+=1
            np.testing.assert_array_equal(b.filter(z,p,8),expected)
            with self.assertRaises(ValueError):b.filter(z,p,4096)
            with self.assertRaises(ValueError):b.filter(z,(('foreign',2,False),))
            with self.assertRaises(ValueError):b.filter(z,(('f0',8,False),))
