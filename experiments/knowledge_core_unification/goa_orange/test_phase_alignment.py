import unittest
import numpy as np
from .phase_alignment import fit_orientation,fit_complex_diagonal,real_planes,complex_planes

class PhaseAlignmentTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=np.exp(1j*r.uniform(-np.pi,np.pi,(80,32)));self.g=np.repeat(np.arange(8),10);self.p=r.permutation(32);self.rot=np.exp(1j*r.uniform(-np.pi,np.pi,32))
    def test_exact_rotation_and_permutation(self):
        y=self.x[:,self.p]*self.rot;m=fit_orientation(self.x,y,self.g,permute=True)
        self.assertEqual(m.permutation,tuple(self.p));np.testing.assert_allclose(m.apply(self.x),y,atol=2e-15,rtol=0)
        np.testing.assert_allclose(abs(m.apply(self.x)),1,atol=2e-15,rtol=0)
        np.testing.assert_allclose(m.apply(self.x)@m.apply(self.x).conj().T,self.x@self.x.conj().T,atol=3e-14)
    def test_weight_equal_group_not_rows(self):
        y=self.x*self.rot;m=fit_orientation(self.x,y,self.g)
        x=np.concatenate((self.x,np.tile(self.x[:10],(9,1))));yy=np.concatenate((y,np.tile(y[:10],(9,1))));g=np.concatenate((self.g,np.zeros(90,int)))
        np.testing.assert_allclose(m.rotor,fit_orientation(x,yy,g).rotor,atol=2e-15)
    def test_revision_change_local_plane(self):
        y=self.x*self.rot;m=fit_orientation(self.x,y,self.g);y[:10,4]*=np.exp(1j*.3);n=fit_orientation(self.x,y,self.g)
        self.assertNotEqual(m.rotor[4],n.rotor[4]);self.assertEqual(m.rotor[:4],n.rotor[:4]);self.assertEqual(m.rotor[5:],n.rotor[5:])
    def test_cancellation_and_invalid(self):
        x=np.ones((4,2),complex);y=x.copy();y[2:]*=-1
        with self.assertRaises(ValueError):fit_orientation(x,y,[0,0,1,1])
        with self.assertRaises(ValueError):fit_orientation(x*2,y,[0,0,1,1])
        with self.assertRaises(ValueError):fit_orientation(x,y,[0,0,0,0])
    def test_complex_control_and_encoding(self):
        np.testing.assert_array_equal(complex_planes(real_planes(self.x)),self.x)
        a,b=fit_complex_diagonal(self.x,self.x*self.rot,self.g)
        np.testing.assert_allclose(a,self.rot,atol=2e-15);np.testing.assert_allclose(b,0,atol=2e-15)
