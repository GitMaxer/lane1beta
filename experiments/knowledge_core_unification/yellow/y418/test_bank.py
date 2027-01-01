import unittest,numpy as np
from .bank import Bank
from ..y395.profile import conservative
class Test(unittest.TestCase):
 def test_exact_revision_and_revoke(self):
    rng=np.random.default_rng(20261231);b=Bank('owner');g={str(i):rng.integers(0,129,(i%3+1,8,2)) for i in range(12)}
    for k,v in g.items():b.put(k,0,v,owner='owner',generation=b.generation)
    def check():
        for k in g:np.testing.assert_array_equal(b.exclude(k,owner='owner',generation=b.generation)[0],conservative(np.concatenate([v for s,v in g.items() if s!=k])))
    check();old=b.generation;g['3']=rng.integers(0,129,(2,8,2));b.put('3',1,g['3'],owner='owner',generation=b.generation);check()
    with self.assertRaises(ValueError):b.exclude('3',owner='owner',generation=old)
    with self.assertRaises(ValueError):b.put('3',1,g['3'],owner='owner',generation=b.generation)
    b.revoke('3',1,owner='owner',generation=b.generation);del g['3'];check()
    with self.assertRaises(ValueError):b.exclude('3',owner='owner',generation=b.generation)
    with self.assertRaises(ValueError):b.put('3',1,np.ones((1,8,2),dtype=int),owner='owner',generation=b.generation)
    with self.assertRaises(ValueError):b.exclude('1',owner='wrong',generation=b.generation)
 def test_input_copy(self):
    b=Bank('x');a=np.full((2,8,2),5,dtype=np.uint8);b.put('a',0,a,owner='x',generation=0);b.put('b',0,np.full((1,8,2),7),owner='x',generation=1);a[:]=0
    np.testing.assert_array_equal(b.exclude('b',owner='x',generation=2)[0],np.full((8,2),5))
if __name__=='__main__':unittest.main()
