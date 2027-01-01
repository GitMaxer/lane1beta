import unittest
import numpy as np
from .tensor_sketch import TensorSketch
from .tensor_sparsify import TransientSparsifier

class SparsifierTests(unittest.TestCase):
    def test_exact_bounds_many_shapes(self):
        for seed in range(4):
            rng=np.random.default_rng(seed+15501)
            for p,q,w in ((24,16,32),(24,24,64),(9,17,127),(3,4,1),(24,16,512)):
                op=TensorSketch.create(p,q,w,seed+7)
                plan=TransientSparsifier(op,.25,.25,min_pair_savings=.01)
                for k in range(20):
                    a=rng.normal(size=p);b=rng.normal(size=q)
                    if k%2:
                        a[p//2:]*=.001;b[q//2:]*=.001
                    pin=(a.tobytes(),b.tobytes())
                    d=plan.bind(a,b)
                    exact=op.bind_fast(a,b,'direct')
                    self.assertEqual(pin,(a.tobytes(),b.tobytes()))
                    if d.accepted:
                        aa=np.where(d.left_mask,a,0);bb=np.where(d.right_mask,b,0)
                        err=np.linalg.norm(np.outer(a,b)-np.outer(aa,bb))
                        self.assertAlmostEqual(err,d.truncation_outer_bound,places=11)
                        real=np.linalg.norm(exact-d.value)
                        self.assertLessEqual(real,d.truncation_sketch_bound+1e-10)
                        self.assertLessEqual(real/max(np.linalg.norm(exact),1e-100),.25+1e-10)
                        self.assertLess(d.realized_input_pairs,d.full_pairs)
                    else:
                        np.testing.assert_allclose(d.value,exact,atol=1e-10,rtol=1e-10)

    def test_known_sparse_accepted(self):
        op=TensorSketch.create(24,16,512,551)
        s=TransientSparsifier(op,.05,.05,min_pair_savings=.1)
        a=np.r_[1.,np.ones(23)*1e-4];b=np.r_[1.,np.ones(15)*1e-4]
        d=s.bind(a,b)
        self.assertTrue(d.accepted)
        self.assertEqual(d.selected_support,(1,1))
        self.assertEqual(d.realized_input_pairs,1)
        self.assertLessEqual(d.relative_sketch_bound,.05)

    def test_dense_or_uncertain_fallback(self):
        op=TensorSketch.create(24,16,32,552)
        s=TransientSparsifier(op,.01,.01,min_pair_savings=.1)
        a,b=np.ones(24),np.ones(16)
        d=s.bind(a,b)
        self.assertFalse(d.accepted)
        np.testing.assert_array_equal(d.value,op.bind_fast(a,b,'dense'))
        d=s.bind(a,b,uncertainty=.9)
        self.assertEqual(d.reason,'uncertain')
        self.assertFalse(d.attempted)
        d=s.bind(a,b,fixed_fraction=.5)
        self.assertEqual(d.reason,'outer_or_sketch_budget')
        np.testing.assert_array_equal(d.value,op.bind_fast(a,b,'dense'))

    def test_zero_and_cancelled_sketch(self):
        op=TensorSketch([0,0],[0,0],[1,-1],[1,1],1)
        s=TransientSparsifier(op,.2,.2,min_pair_savings=.01)
        d=s.bind([0.,0.],[1,2])
        self.assertFalse(d.accepted);self.assertEqual(d.reason,'zero_input')
        d=s.bind([1.,1.],[1,2])
        self.assertFalse(d.accepted)
        np.testing.assert_array_equal(d.value,np.zeros(1))

    def test_immutable_validation(self):
        op=TensorSketch.create(3,3,8,7)
        s=TransientSparsifier(op)
        with self.assertRaises((AttributeError,TypeError)):s.max_bucket_occupancy=0
        d=s.bind([1,0,0],[0,1,0])
        with self.assertRaises(ValueError):d.left_mask.setflags(write=True)
        with self.assertRaises(ValueError):d.value.setflags(write=True)
        with self.assertRaises(ValueError):s.bind([1,0,0],[0,1,0],uncertainty=-1)
        with self.assertRaises(ValueError):s.bind([1,0,0],[0,1,0],fixed_fraction=0)
        with self.assertRaises(ValueError):TransientSparsifier(op,max_outer_error=np.nan)
        with self.assertRaises(FloatingPointError):s.bind([1e308,0,0],[0,1,0])

if __name__=='__main__':unittest.main()
