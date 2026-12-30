"""Synthetic mechanical validation, distinct from actual source projections."""
import unittest
import numpy as np
from operators import *


class OperatorTests(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(42)
    def random(self):return unit(self.rng.normal(size=64))

    def test_octonion_compiled_basis_matches_recursive(self):
        e=np.eye(8,dtype=np.float32)
        for i in range(8):
            for j in range(8):np.testing.assert_array_equal(cd(e[i],e[j]),cd_reference(e[i],e[j]))
        for i in range(32):
            a=self.rng.normal(size=8).astype(np.float32);b=self.rng.normal(size=8).astype(np.float32)
            np.testing.assert_allclose(cd(a,b),cd_reference(a,b),atol=2e-6,rtol=2e-6)
            self.assertAlmostEqual(float(np.linalg.norm(cd(a,b))),float(np.linalg.norm(a)*np.linalg.norm(b)),delta=8e-6)

    def test_octonion_normed_block_adjoint_inverse(self):
        # Equal block norm yields orthogonal direct-sum action; no claim that
        # all globally unit vector keys have equal block norms.
        for _ in range(24):
            x=self.random();y=self.rng.normal(size=(8,8)).astype(np.float32)
            y=(y/np.linalg.norm(y,axis=1,keepdims=True)/S).reshape(64)
            z=bind('octonion',x,y);self.assertLess(relative_error(adjoint('octonion',z,y),x),1e-6)
            self.assertLess(relative_error(guarded_inverse('octonion',z,y),x),1e-6)
            self.assertAlmostEqual(float(np.linalg.norm(z)),1,delta=1e-6)

    def test_octonion_actual_nonuniform_block_inverse_is_different(self):
        for _ in range(24):
            x=self.random();y=self.random();z=bind('octonion',x,y)
            inv=guarded_inverse('octonion',z,y)
            self.assertIsNotNone(inv);self.assertLess(relative_error(inv,x),1e-6)
            self.assertGreater(relative_error(adjoint('octonion',z,y),x),.01)

    def test_vtb_reference_equation_and_inverse_guard(self):
        x=self.random();y=unit(np.eye(8,dtype=np.float32).reshape(64))
        v=S*y.reshape(8,8);z=bind('vtb',x,y)
        np.testing.assert_allclose(z,np.kron(np.eye(8),v)@x,atol=1e-7)
        self.assertLess(relative_error(adjoint('vtb',z,y),x),1e-6)
        self.assertLess(relative_error(guarded_inverse('vtb',z,y),x),1e-6)
        singular=np.ones(64,dtype=np.float32)/8
        self.assertIsNone(guarded_inverse('vtb',bind('vtb',x,singular),singular))
        self.assertGreater(relative_error(adjoint('vtb',bind('vtb',x,singular),singular),x),.1)

    def test_all_bilinear_adjoint_inner_products_both_directions(self):
        for _ in range(32):
            x,y,c=self.random(),self.random(),self.random()
            for m in ('map','octonion','vtb'):
                z=bind(m,x,y).astype(np.float64);dot=float(z@c)
                self.assertAlmostEqual(dot,float(x.astype(np.float64)@adjoint(m,c,y)),delta=2e-7)
                self.assertAlmostEqual(dot,float(y.astype(np.float64)@reverse_adjoint(m,c,x)),delta=2e-7)

    def test_native_style_fixed_exact_and_noncommuting(self):
        x=self.random()
        for r in range(4):self.assertEqual(x.tobytes(),native_unbind(native_bind(x,r),r).tobytes())
        self.assertFalse(np.array_equal(native_bind(native_bind(x,0),1),native_bind(native_bind(x,1),0)))

    def test_map_bipolar_inverse_and_arbitrary_commutativity(self):
        x,y=self.random(),self.random();key=(2*self.rng.integers(0,2,size=64).astype(np.float32)-1)/8
        self.assertEqual(x.tobytes(),adjoint('map',bind('map',x,key),key).tobytes())
        self.assertEqual(bind('map',x,y).tobytes(),bind('map',y,x).tobytes())
        y=np.zeros(64,dtype=np.float32);y[0]=1
        self.assertIsNone(guarded_inverse('map',bind('map',x,y),y))

    def test_orthogonal_vtb_transpose_inverse_with_rank_deficient_raw_key(self):
        x=self.random();key=np.ones(64,dtype=np.float32)/8
        q=orth_matrix(key).astype(np.float64)
        np.testing.assert_allclose(q.T@q,np.eye(8),atol=2e-7)
        self.assertLess(relative_error(adjoint('orthogonal_vtb',bind('orthogonal_vtb',x,key),key),x),1e-6)
        # Deliberately no linear reverse-key map for QR.
        with self.assertRaises(ValueError):reverse_adjoint('orthogonal_vtb',x,key)

    def test_octonion_and_vtb_are_not_associative(self):
        x,y,z=self.random(),self.random(),self.random()
        for mode in ('octonion','vtb'):
            self.assertGreater(relative_error(bind(mode,bind(mode,x,y),z),bind(mode,x,bind(mode,y,z))),.1)

    def test_no_differentiation_for_exact_input_alias(self):
        x,y=self.random(),self.random()
        for mode in ARMS:
            self.assertEqual(bind(mode,x,y,0).tobytes(),bind(mode,x.copy(),y,0).tobytes())
        with self.assertRaises(ValueError):bind('map',np.ones(63),y)
        with self.assertRaises(ValueError):bind('map',np.r_[np.nan,np.ones(63)],y)
        with self.assertRaises(ValueError):bind('native_style',x,y,4)

if __name__=='__main__':unittest.main()
