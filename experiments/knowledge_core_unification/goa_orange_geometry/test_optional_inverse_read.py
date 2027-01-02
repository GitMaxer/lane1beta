import unittest
import numpy as np
from .optional_inverse_read import *
class TestInverseRead(unittest.TestCase):
    def setUp(self):
        self.p=np.array([1,0,2]);self.support=np.ones(3,bool);self.base=np.array([[1.,.9,0.],[2.,0.,1.],[.5,.4,.3]])
    def test_support(self):
        self.assertTrue(support_closed(self.support,self.p));self.assertFalse(support_closed([True,False,True],self.p))
    def test_gate(self):
        self.assertEqual(pre_gate(self.base,.2,.5,True).sum(),2)
        self.assertEqual(pre_gate(self.base,.2,.5,False).sum(),0)
    def test_blend(self):
        m=pre_gate(self.base,.2,.5,True);b=np.ones((m.sum(),3));z,q=blend_admitted(self.base,m,b,self.p,self.support,.5,'all')
        self.assertEqual(z[~m].tobytes(),self.base[~m].tobytes());self.assertEqual(q.sum(),m.sum())
    def test_disagree(self):
        m=np.ones(3,bool);b=self.base[:,self.p].copy();z,q=blend_admitted(self.base,m,b,self.p,self.support,.5,'stronger_disagree')
        self.assertEqual(q.sum(),0);self.assertEqual(z.tobytes(),self.base.tobytes())
    def test_missing(self):
        m=np.array([True,False,False])
        with self.assertRaises(ValueError):blend_admitted(self.base,m,np.ones((1,3)),self.p,[True,False,True],.5,'all')
    def test_random(self):
        m=random_mask(20,7,1);self.assertEqual(m.sum(),7);self.assertTrue(np.array_equal(m,random_mask(20,7,1)))
    def test_bad_action(self):
        with self.assertRaises(ValueError):support_closed(self.support,[1,0,9])
    def test_zero_read_refusal(self):
        m=np.zeros(3,bool);z,q=blend_admitted(self.base,m,np.empty((0,3)),self.p,[True,False,True],0.,'all')
        self.assertEqual(z.tobytes(),self.base.tobytes());self.assertEqual(q.sum(),0)
