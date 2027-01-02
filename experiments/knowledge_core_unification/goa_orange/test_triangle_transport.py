"""G73 exact triangle support, equal-bit box and common-source correlation."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import unittest
import numpy as np
from .triangle_transport import triangle_cell,box_cell,simplex_box,AffineImage,joint_image,support_bounds,exact_support_oracle,encode_source,triangular_envelope
from .cross_space import _SIMPLEX

class TriangleTransportTests(unittest.TestCase):
    def test_exact_mapped_containment_rational_extrema_and_brute_vertices(self):
        rng=np.random.default_rng(42)
        for depth in (0,1,3,6,16):
            p=rng.dirichlet(np.ones(3),size=3);cell=triangle_cell(triangular_envelope(p,(depth,)*3),f'p:{depth}')
            M=rng.normal(size=(6,5));t=rng.normal(size=5);U=rng.normal(size=(12,5));im=AffineImage(cell,M,t);b=support_bounds(im,U)
            true=((p@_SIMPLEX).reshape(-1)@M+t)@U.T;self.assertTrue(np.all(true>=b.lower));self.assertTrue(np.all(true<=b.upper))
            vertices=np.asarray([np.concatenate(v)for v in product(*cell.vertices)]);values=(vertices@M+t)@U.T
            self.assertTrue(np.all(values.min(0)>=b.lower));self.assertTrue(np.all(values.max(0)<=b.upper));np.testing.assert_allclose(values.min(0),b.lower,rtol=0,atol=1e-10)
            for i in range(len(U)):
                lo,hi=exact_support_oracle(im,U[i]);self.assertLessEqual(Fraction.from_float(b.lower[i]),lo);self.assertGreaterEqual(Fraction.from_float(b.upper[i]),hi)
            self.assertEqual(cell.logical_bits,2*depth*3);self.assertFalse(b.execution_permitted)

    def test_same_bits_box_bounds_and_domain_refusal(self):
        p=np.array([[.1,.2,.7],[.3,.3,.4]]);x=p@_SIMPLEX;lo,hi=simplex_box(2);box=box_cell(x,(4,4),lo,hi,'p');tri=triangle_cell(triangular_envelope(p,(4,4)),'p')
        self.assertEqual(box.logical_bits,tri.logical_bits);self.assertIsNone(box_cell(x+100,(4,4),lo,hi,'p'))
        self.assertTrue(np.all(x>=box.vertices.min(1)));self.assertTrue(np.all(x<=box.vertices.max(1)))
        with self.assertRaisesRegex(ValueError,'exact box code/vertex'):replace(box,vertices=box.vertices+1.)
        with self.assertRaisesRegex(ValueError,'exact G73 code/vertex'):replace(tri,vertices=tri.vertices+1.)

    def test_common_source_correlation_exact_cancellation_not_independent(self):
        p=np.array([[.3,.2,.5],[.4,.4,.2]]);c=triangle_cell(triangular_envelope(p,(3,3)),'same');rng=np.random.default_rng(9);M=rng.normal(size=(4,3));t=rng.normal(size=3)
        a=AffineImage(c,M,t);b=AffineImage(c,M,t);j=joint_image((a,b));U=np.column_stack((np.eye(3),-np.eye(3)));joint=support_bounds(j,U);left=support_bounds(a,np.eye(3));right=support_bounds(b,-np.eye(3))
        self.assertTrue(np.all(np.asarray(joint.upper)-joint.lower<1e-10));self.assertTrue(np.all(np.asarray(left.upper)+right.upper-np.asarray(left.lower)-right.lower>1e-3))
        other=triangle_cell(triangular_envelope(p,(3,3)),'same');self.assertRaisesRegex(ValueError,'common exact source cell',joint_image,(a,AffineImage(other,M,t)))

    def test_predicted_cell_not_real_target_truth_bound(self):
        p=np.array([[.2,.3,.5]]);c=triangle_cell(triangular_envelope(p,(6,)),'p');M=np.eye(2);im=AffineImage(c,M,np.zeros(2));b=support_bounds(im,np.eye(2));y=(p@_SIMPLEX).reshape(-1)
        self.assertTrue(np.all(y>=b.lower)and np.all(y<=b.upper));self.assertTrue(np.any(y+10>np.asarray(b.upper)));self.assertFalse(im.execution_permitted)

    def test_fit_only_source_encoder_all_points_explicit(self):
        raw=np.array([[0.,3.,100.,-100.],[1.,-2.,-40.,70.]]);p,x=encode_source(raw,np.zeros(4),np.ones(4));np.testing.assert_allclose(p.sum(-1),1.,atol=1e-15);self.assertEqual(x.shape,(2,4));self.assertTrue(np.isfinite(p).all())
