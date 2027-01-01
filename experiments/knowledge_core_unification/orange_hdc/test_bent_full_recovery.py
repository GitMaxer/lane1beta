import unittest,numpy as np
from bent_predicate_field import PredicateField
from bent_full_recovery import recover
class FullRecovery(unittest.TestCase):
    def test_exact_and_unsafe(self):
        r=np.random.default_rng(123)
        roles=tuple('f'+str(i)for i in range(24));x=r.integers(0,64,(10,24))
        for g in (1,4):
            b=PredicateField(123,roles,4096,g,64);z=b.encode(x)
            for mode in ('walsh','dense'):np.testing.assert_array_equal(recover(b,z,0,mode),x)
            z[:,0,:128]+=1
            np.testing.assert_array_equal(recover(b,z,128),x)
            with self.assertRaises(ValueError):recover(b,z,b.width//2)
            with self.assertRaises(ValueError):recover(b,np.zeros_like(z),0)
