import unittest
import numpy as np
from source_key_capacity import key,Memory
class Test(unittest.TestCase):
 def test_rect_and_scope(self):
  p=((1,2,3),(1,4,3),(5,2,3),(5,4,3));a=np.prod([key(5,x,512,'product')for x in p],axis=0);self.assertTrue(np.all(a==1));b=np.prod([key(5,x,512,'whole')for x in p],axis=0);self.assertFalse(np.all(b==1));np.testing.assert_array_equal(key(5,p[0],512,'whole'),key(5,p[0],512,'whole'));self.assertFalse(np.array_equal(key(5,(1,2,3),512,'whole'),key(5,(2,1,3),512,'whole')))
 def test_revision(self):
  r=np.random.default_rng(42);book=r.integers(0,2,(32,512),dtype=np.int8)*2-1
  for kind in('whole','product','correlated'):
   m=Memory(5,book,kind);x=(1,2,3);m.insert(x,0,9);self.assertEqual(m.verified(x,0),9);m.replace(x,0,9,1,7);self.assertEqual(m.verified(x,1),7);self.assertIsNone(m.verified(x,0));before=m.trace.copy()
   with self.assertRaises(ValueError):m.replace(x,0,9,2,8)
   np.testing.assert_array_equal(before,m.trace);m.retract(x,1,7,2);self.assertIsNone(m.verified(x,1));self.assertTrue(np.all(m.trace==0))
