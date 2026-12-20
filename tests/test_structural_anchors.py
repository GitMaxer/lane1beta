import unittest
import numpy as np
from ziwago.scco.structural_anchors import select_anchors,mask_pairs,deformation,compact_order_stream

class TestStructuralAnchors(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,1]*6);p=np.eye(2)[self.y];self.x=np.c_[p,p,np.zeros_like(p)]
    def test_redundant_support(self):
        # Two redundant relations; a lone deletion doesn't break function,
        # but removing both does. Fixed nonlinear diagnostic for this unit test.
        def pred(x):return 4*np.maximum(x[:,:2],x[:,2:4])
        s=select_anchors(self.x,self.y,0,pred,max_evaluations=8)
        self.assertEqual(s.keep,(0,));self.assertEqual(s.single_delta,(0.,0.,0.));self.assertTrue(s.exhausted)
    def test_required_pair(self):
        s=select_anchors(self.x,self.y,0,lambda x:4*x[:,:2],max_evaluations=8)
        self.assertEqual(s.keep,(0,));self.assertGreater(s.single_delta[0],.5)
    def test_budget_and_invalid(self):
        s=select_anchors(self.x,self.y,0,lambda x:4*x[:,:2],max_evaluations=4)
        self.assertEqual(s.evaluated,4);self.assertFalse(s.exhausted)
        with self.assertRaises(ValueError):select_anchors(self.x,self.y,0,lambda x:x[:,:2],max_evaluations=3)
        with self.assertRaises(ValueError):mask_pairs(self.x,0,(1,1))
    def test_no_mutation_geometry(self):
        old=self.x.copy();a=mask_pairs(self.x,0,(0,));np.testing.assert_array_equal(self.x,old);self.assertEqual(deformation(old,old),0);self.assertAlmostEqual(deformation(old,a),0)
    def test_compact_replay(self):
        x=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0]],np.uint8);r=np.ones_like(x);t=np.arange(4);g=((0,1),(0,2))
        a,c=compact_order_stream(x,r,t,g,(0,1));b,d=compact_order_stream(x,r,t,g,(1,));np.testing.assert_array_equal(b[:,2:],a[:,2:]);self.assertFalse(b[:,:2].any());self.assertEqual((c,d),(8,4))
        z,e=compact_order_stream(x,r,t,g,());self.assertFalse(z.any());self.assertEqual(e,0)
