import unittest
import numpy as np
from .envelope import recurrent,decompose,replay
class Tests(unittest.TestCase):
    def test_exact_max(self):
        rng=np.random.default_rng(42);t=rng.integers(0,128,(128,4));w=np.full((128,4),.15,dtype='<f4')
        initial=np.zeros(128,dtype='<f4');p=initial.copy();zs=[];ss=[];chem=[]
        for i in range(10):
            ach=i/10;chem.append(ach);z=rng.uniform(0,3,128).astype('<f4');z[::2]=0
            r=recurrent(p,t,w,.7,ach);s=np.clip(np.maximum(z,r),0.,2.);src=np.where(s==0,-1,np.where(r>z,-2,0))
            q,a=decompose(s,src,p,t,w,.7,ach);self.assertEqual(a['error'],0);zs.append(q);ss.append(s);p=s
        np.testing.assert_array_equal(replay(initial,zs,t,w,.7,chem),ss)
    def test_no_hidden_event_inference(self):
        t=np.arange(128).reshape(-1,1);w=np.full((128,1),.1,dtype='<f4');p=np.ones(128,dtype='<f4');s=recurrent(p,t,w,.7,.5)
        z,a=decompose(s,np.full(128,-2),p,t,w,.7,.5);self.assertEqual(a['suppressed_unknown'],128);self.assertTrue(np.all(z==0))
        with self.assertRaises(ValueError):decompose(s/2,np.full(128,-2),p,t,w,.7,.5)
