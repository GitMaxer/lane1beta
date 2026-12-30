import unittest,numpy as np
from hmce_h5 import *
class Tests(unittest.TestCase):
 def test_masks_and_quantization(self):
  g=np.random.default_rng(42);x=g.normal(size=(3,42)).astype(np.float32);a=g.random((3,64),dtype=np.float32);k=g.random((3,64))>.2;b=g.integers(0,4,(3,64),dtype=np.uint8);a[~k]=np.nan;r=record(x,a,k,b);v,m,s=read(r);self.assertEqual(r.nbytes,3*256);self.assertTrue(np.array_equal(k,m));self.assertTrue(np.array_equal(b,s));self.assertTrue(np.isnan(v[~k]).all());self.assertLessEqual(np.abs(v[k]-a[k]).max(),1/510+1e-7)
 def test_bad_field_refuses(self):
  with self.assertRaises(ValueError):record(np.zeros((1,42),np.float32),np.full((1,64),2,np.float32),np.ones((1,64),bool),np.zeros((1,64),np.uint8))
 def test_actual_equal_size(self):
  r=eval_world(5003,128);self.assertEqual({v['record_bytes']for v in r['models'].values()},{256});self.assertTrue(r['models']['typed_hybrid']['exact_anchor_revision']);self.assertEqual(r['models']['typed_hybrid']['B_full_exact'],128);self.assertTrue(all(v['identity']['unique_correct']==0 for v in eval_world(5003,128,True)['models'].values()))
if __name__=='__main__':unittest.main()
