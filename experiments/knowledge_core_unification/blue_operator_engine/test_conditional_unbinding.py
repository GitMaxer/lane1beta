import unittest
import numpy as np
from .tensor_sketch import TensorSketch
from .conditional_unbinding import (CoordinateCertificate,SubspaceCertificate,RecoveryCaps,prepare_conditional,prepare_dense,induced_dense,prepare_unknown_sparse)


class ConditionalUnbindingTests(unittest.TestCase):
    def test_support_exact_against_explicit_outer_induced_dense(self):
        x=np.array([.2,0.,-.7,0.,.5]);y=np.array([.7,-.3,1.]);op=TensorSketch([0,2,4,0,6],[1,3,7],[1,-1,1,-1,1],[1,-1,1],16)
        c=CoordinateCertificate(5,(0,2,4),'declared support')
        a=prepare_conditional(op,y,c);b=prepare_dense(op,y,c,explicit_outer=True)
        self.assertEqual(a.status,'qualified');self.assertEqual(b.status,'qualified')
        A=induced_dense(op,y,c);B=induced_dense(op,y,c,explicit_outer=True);np.testing.assert_allclose(A,B,atol=1e-14)
        z=op.bind(x,y,'outer');np.testing.assert_allclose(A@x[list(c.indices)],z,atol=1e-14)
        for model in (a.model,b.model):
            r=model.recover(z,noise_bound=0.,max_error_bound=1e-7);self.assertEqual(r.status,'conditional_recovered');np.testing.assert_allclose(r.value,x,atol=1e-12);self.assertGreaterEqual(r.error_bound,np.linalg.norm(r.value-x));self.assertFalse(r.execution_permitted)
        with self.assertRaises(ValueError):a.model.known.setflags(write=True)
    def test_known_left_side_roles_distinct(self):
        op=TensorSketch([1,4,9],[0,2,6,8],[1,-1,1],[-1,1,1,-1],16);y=np.array([.3,-.6,.9]);x=np.array([.1,.2,-.4,.7]);c=CoordinateCertificate.full(4)
        a=prepare_conditional(op,y,c,known_side='left');self.assertEqual(a.status,'qualified');v=a.model.recover(op.bind(y,x),noise_bound=0.,max_error_bound=1e-7)
        np.testing.assert_allclose(v.value,x,atol=1e-12)
    def test_hash_collision_and_outside_support_indistinguishable(self):
        op=TensorSketch([0,0],[1],[1,-1],[1],4);y=np.ones(1)
        a=prepare_conditional(op,y,CoordinateCertificate.full(2));self.assertEqual(a.status,'hash_collision_refused')
        v1=np.array([1.,0.]);v2=np.array([0.,-1.]);np.testing.assert_array_equal(op.bind(v1,y),op.bind(v2,y))
        # External support determines a conditional answer, not the actual
        # outside-support source. Such data cannot prove the certificate.
        a=prepare_conditional(op,y,CoordinateCertificate(2,(0,),'external'));r=a.model.recover(op.bind(v2,y),noise_bound=0.,max_error_bound=1e-7)
        np.testing.assert_allclose(r.value,v1);self.assertNotEqual(r.value.tobytes(),v2.tobytes())
    def test_known_zero_cancel_and_near_collision(self):
        op=TensorSketch([0,1],[0,0],[1,1],[1,1],4);a=prepare_conditional(op,np.array([1.,-1.]),CoordinateCertificate.full(2));self.assertEqual(a.status,'known_factor_zero_refused')
        op=TensorSketch([0,1],np.arange(8),[1,1],np.ones(8),8);y=np.ones(8);y[0]+=1e-9
        a=prepare_conditional(op,y,CoordinateCertificate.full(2));self.assertEqual(a.status,'spectral_condition_refused')
        self.assertIsNone(prepare_dense(op,y,CoordinateCertificate.full(2)).model)
    def test_global_convolution_singular_but_restricted_valid(self):
        op=TensorSketch([0,1],[0,1],[1,1],[1,1],4);y=np.ones(2);a=prepare_conditional(op,y,CoordinateCertificate.full(2));self.assertEqual(a.status,'qualified');self.assertEqual(a.diagnostics['fourier_abs_min'],0.)
        x=np.array([.25,-.6]);np.testing.assert_allclose(a.model.recover(op.bind(x,y),noise_bound=0.,max_error_bound=1e-7).value,x,atol=1e-12)
    def test_subspace_rank_even_with_global_collisions_and_unknown_refusal(self):
        rng=np.random.default_rng(4337);op=TensorSketch.create(32,8,16,11);u=np.linalg.qr(rng.normal(size=(32,3)))[0];c=SubspaceCertificate(u,'independent declared basis');y=rng.normal(size=8)
        a=prepare_conditional(op,y,c);self.assertEqual(a.status,'qualified');x=u@np.array([.2,.3,-.5]);r=a.model.recover(op.bind(x,y),noise_bound=0.,max_error_bound=1e-7);np.testing.assert_allclose(r.value,x,atol=1e-11)
        self.assertIsNone(prepare_conditional(op,y,CoordinateCertificate.full(32)).model);self.assertIsNone(prepare_unknown_sparse(op,y,1).model)
    def test_uncertainty_and_residual(self):
        rng=np.random.default_rng(51);op=TensorSketch([0,1],[0,3],[1,1],[1,1],8);y=np.array([.6,.9]);c=CoordinateCertificate.full(2);a=prepare_conditional(op,y,c);x=np.array([.3,-.2]);z=op.bind(x,y)
        noise=rng.normal(size=8);noise*=.01/np.linalg.norm(noise)
        r=a.model.recover(z+noise,noise_bound=.01,max_error_bound=.1);self.assertEqual(r.status,'conditional_recovered');self.assertGreaterEqual(r.error_bound,np.linalg.norm(r.value-x))
        self.assertEqual(a.model.recover(z+noise,noise_bound=.01,max_error_bound=.00001).status,'uncertainty_refused')
        self.assertEqual(a.model.recover(z+noise,noise_bound=0.,max_error_bound=1.).status,'residual_refused')
    def test_unknown_support_uniform_and_omp(self):
        op=TensorSketch([0,1,2,3],[0,4],np.ones(4),np.ones(2),8);y=np.array([1.,1.]);a=prepare_unknown_sparse(op,y,2);self.assertEqual(a.status,'qualified');x=np.array([0.,.4,0.,-.8]);r=a.model.recover(op.bind(x,y),noise_bound=0.,max_error_bound=1e-7);self.assertEqual(r.status,'conditional_recovered');self.assertEqual(r.support,(1,3));np.testing.assert_allclose(r.value,x,atol=1e-12)
        # Global convolution periodic/collinear fails uniform uniqueness.
        b=TensorSketch([0,4],[0,4],np.ones(2),np.ones(2),8);self.assertEqual(prepare_unknown_sparse(b,y,1).status,'uniform_coherence_refused')
    def test_unknown_sparse_certificate_not_source_membership_proof(self):
        # Sum-zero circular kernel hides a constant dense offset. The uniform
        # 1-sparse class is unique, but an outside-class dense source can
        # produce the exact same measurement. Conditional, never a fact.
        op=TensorSketch([0,1,2,3],np.arange(4),np.ones(4),np.ones(4),4)
        y=np.array([1.,-1.,0.,0.]);a=prepare_unknown_sparse(op,y,1)
        self.assertEqual(a.status,'qualified')
        sparse=np.array([1.,0.,0.,0.]);dense=sparse+2.
        np.testing.assert_array_equal(op.bind(sparse,y),op.bind(dense,y))
        r=a.model.recover(op.bind(dense,y),noise_bound=0.,max_error_bound=1e-7)
        np.testing.assert_allclose(r.value,sparse,atol=1e-12);self.assertGreater(np.linalg.norm(r.value-dense),1.)

    def test_compositional_range_certificate_without_target(self):
        rng=np.random.default_rng(441);o1=TensorSketch.create(8,4,12,43);o2=TensorSketch.create(12,5,8,53);y1=rng.normal(size=4);y2=rng.normal(size=5);c1=CoordinateCertificate(8,(1,3),'external support')
        a=prepare_conditional(o1,y1,c1);self.assertEqual(a.status,'qualified');U=np.linalg.qr(induced_dense(o1,y1,c1),mode='reduced')[0];c2=SubspaceCertificate(U,'derived known-factor first range','derived_range');b=prepare_conditional(o2,y2,c2);self.assertEqual(b.status,'qualified')
        x=c1.expand(np.array([.4,-.9]));z=o1.bind(x,y1);w=o2.bind(z,y2);r2=b.model.recover(w,noise_bound=0.,max_error_bound=1e-7);r1=a.model.recover(r2.value,noise_bound=r2.error_bound,max_error_bound=1e-6);np.testing.assert_allclose(r1.value,x,atol=1e-10)
    def test_budget_and_invalid_inputs(self):
        op=TensorSketch.create(16,8,64,5);c=CoordinateCertificate.full(16);a=prepare_conditional(op,np.ones(8),c,caps=RecoveryCaps(max_gram_cells=10));self.assertEqual(a.status,'budget_refused')
        with self.assertRaises(ValueError):SubspaceCertificate(np.ones((4,2)),'not orthonormal')
        with self.assertRaises(ValueError):prepare_conditional(op,np.ones(8),c,condition_cap=float('nan'))

if __name__=='__main__':unittest.main()
