import unittest
import numpy as np
from .lexical_phase_rotor import *

class TestLexicalPhaseRotor(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(27,128));self.x/=np.linalg.norm(self.x,axis=1,keepdims=True)
        self.g=np.repeat([1,2,3],9);self.z=fpe(self.x,phase_bank(64,7),1.)
        self.r=np.exp(1j*r.uniform(-2,2,32));self.y=self.z*self.r
    def test_exact_unit_rotor(self):
        op=fit_complex(self.z,self.y,self.g,'rotor_direct')
        np.testing.assert_allclose(op.a,self.r,atol=1e-14)
        np.testing.assert_allclose(op.apply(self.z),self.y,atol=1e-14)
        d0=np.linalg.norm(self.z[:9]-self.z[9:18],axis=1)
        d1=np.linalg.norm(op.apply(self.z[:9])-op.apply(self.z[9:18]),axis=1)
        np.testing.assert_allclose(d0,d1,atol=1e-14)
        inv=fit_complex(self.z,self.y,self.g,'rotor_inverse')
        np.testing.assert_allclose(inv.apply(op.apply(self.z)),self.z,atol=1e-14)
    def test_complex_same_budget_and_full(self):
        for m in ('rotor_direct','complex_gain','complex_add','complex_anchor','fpe_random'):
            op=fit_complex(self.z,self.y,self.g,m)
            self.assertEqual(op.nbytes,32*16)
        np.testing.assert_allclose(fit_complex(self.z,self.y,self.g,'complex_gain').apply(self.z),self.y,atol=1e-14)
        full=fit_complex(self.z,self.y,self.g,'complex_full')
        self.assertEqual(full.nbytes,64*16)
        np.testing.assert_allclose(full.apply(self.z),self.y,atol=1e-14)
    def test_group_balancing(self):
        op=fit_complex(self.z,self.y,self.g,'rotor_direct')
        a=np.r_[self.z,self.z[:9]];b=np.r_[self.y,self.y[:9]];g=np.r_[self.g,self.g[:9]]
        np.testing.assert_allclose(op.a,fit_complex(a,b,g,'rotor_direct').a,atol=1e-14)
    def test_fpe_bank_and_equal_projection(self):
        w=phase_bank(64,17);W=phase_bank(256,17)
        np.testing.assert_array_equal(w,W[:32]);self.assertEqual(w.nbytes,32*128*8)
        f=fpe(self.x,w,1.);u=euclidean(self.x,w,chord=True)
        self.assertEqual(f.shape,(27,32));self.assertEqual(u.shape,(27,64));self.assertEqual(f.nbytes,u.nbytes)
        np.testing.assert_allclose(np.linalg.norm(u,axis=1),1.,atol=1e-14)
    def test_explicit_rank_and_real_parity(self):
        op=fit_complex(self.z,self.y,self.g,'rotor_direct')
        table=np.r_[self.z,self.y];q=np.arange(27);c=np.stack([q+27,np.roll(q,1)+27,np.roll(q,2)+27],1)
        scores=score_list(op,table,table,q,c)
        self.assertTrue(np.all(np.argmax(scores,axis=1)==0))
        a=op.apply(table[q]);b=table[c];s=np.einsum('nd,nkd->nk',np.c_[a.real,a.imag],np.concatenate((b.real,b.imag),2))/32
        np.testing.assert_allclose(scores,s,atol=1e-14)
    def test_positive_real_controls(self):
        z=euclidean(self.x,phase_bank(64,5))
        y=z+.1
        op=fit_real(z,y,self.g,'euclid_shift')
        np.testing.assert_allclose(op.apply(z),y,atol=1e-14)
        self.assertEqual(op.nbytes,64*8)
        p=fit_real(z,y,self.g,'euclid_diag',.01)
        self.assertEqual(p.nbytes,64*8);self.assertTrue(np.all(p.a>0))
        ridge=fit_real(self.x,self.x,self.g,'raw_ridge',.01)
        self.assertLess(float(np.mean((ridge.apply(self.x)-self.x)**2)),1e-5)
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_complex(self.z*2,self.y,self.g,'rotor_direct')
        with self.assertRaises(ValueError):fit_real(self.x,self.x[:-1],self.g,'raw_ridge')
        with self.assertRaises(ValueError):fpe(self.x,phase_bank(64,5),.03)
