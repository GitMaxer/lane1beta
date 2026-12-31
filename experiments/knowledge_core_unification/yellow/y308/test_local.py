import unittest
import numpy as np
from .local import forward,tangent,matched_dose
class Tests(unittest.TestCase):
    def test_derivative_and_support(self):
        # Generated unique winners, fixed same-step upstream data.
        p=np.zeros(128,dtype='<f4');s=np.zeros((2,128),dtype='<f4');s[0,0]=1.;z=np.array([1.,1.],dtype='<f4');cs=np.ones((2,3),'<f4');cs[:,1]=0.;ng=np.ones(2,'<f4')
        zt=np.tile(np.arange(128).reshape(1,-1,1),(2,1,2));zt[:,:,1]=(zt[:,:,0]+1)%128;rt=zt[0]
        zw=np.full((2,128,2),.5,dtype='<f4');rw=np.full((128,2),.5,dtype='<f4')
        def f(a,b):return forward(p,s,z,cs,.5,1.,ng,zt,rt,a,b,.7)
        v=f(zw,rw);self.assertEqual(v[1][0],0);self.assertEqual(v[1][1],0);c=np.zeros(128);c[0]=1.;c[1]=-1.
        dz,dr,n=tangent(c,p,s,zt,rt,zw,rw,v);self.assertEqual(n,2);self.assertAlmostEqual(dz[0,0,0],1.);self.assertAlmostEqual(dz[0,0,1],-1.)
        a,b,d,ok=matched_dose(zw,rw,dz,dr,.01);self.assertTrue(ok);self.assertGreater(float(f(a,b)[0]@c),float(v[0]@c));np.testing.assert_allclose(a.sum(-1),zw.sum(-1),atol=1e-7)
