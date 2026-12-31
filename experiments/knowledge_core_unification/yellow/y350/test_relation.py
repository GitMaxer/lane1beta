import unittest
import numpy as np
from .relation import compose,perm,drive,centered
from ..y339.relation import transform
class TestComposition(unittest.TestCase):
    def test_order(self):
        P=dict(dest=[1,0,2,3,4,5,6,7],triangle=[[0,1,2]]*8);Q=dict(dest=[0,2,1,3,4,5,6,7],triangle=[[2,0,1]]*8);x=np.arange(32,dtype=float)
        self.assertNotEqual(compose(P,Q),compose(Q,P))
        np.testing.assert_array_equal(transform(transform(x,P),Q),transform(x,compose(P,Q)))
    def test_role_unbind(self):
        for ctx in ('A','B','C','D','E'):
            a=np.zeros((2,128));b=np.zeros_like(a)
            for z in range(2):a[z,drive(23801,'factor','s','A',z)]=.8;b[z,drive(23801,'factor','s',ctx,z)]=.8
            np.testing.assert_array_equal(centered(a,23801,'factor','A'),centered(b,23801,'factor',ctx))
        self.assertFalse(np.array_equal(perm(23801,0,'D'),perm(23801,0,'E')))
if __name__=='__main__':unittest.main()
