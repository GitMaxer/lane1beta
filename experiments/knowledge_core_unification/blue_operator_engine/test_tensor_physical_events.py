import unittest
import numpy as np
from .tensor_sketch import TensorSketch
from .tensor_physical_events import BinaryEventSketch,PrefixBinaryAccumulator,ZeroGateBinarySketch,ungated_dense_binary_float64,stream_window

class PhysicalBinaryTests(unittest.TestCase):
    def test_exact_parity_binary_density(self):
        for seed in range(3):
            rng=np.random.default_rng(seed+731)
            for p,q,w in ((128,128,64),(64,64,512),(31,17,127),(3,3,1)):
                op=TensorSketch.create(p,q,w,seed+7);b=BinaryEventSketch(op)
                self.assertEqual(b.static_bytes,4*w*8)
                for prob in (0.,.01,.25,.5,.95,1.):
                    x=(rng.random(p)<prob).astype(float);y=(rng.random(q)<prob).astype(float)
                    ref=op.bind(x,y,'outer')
                    for mode in ('active','dense','direct','complement'):
                        r=b.receipt(x,y,mode)
                        np.testing.assert_array_equal(r.value,ref)
                        np.testing.assert_array_equal(r.value,b.bind(x,y,mode))
                        if not np.any(x) or not np.any(y):
                            self.assertEqual(r.mode,'zero');self.assertEqual(r.products,0)
                    np.testing.assert_allclose(b.bind(x,y,'fft'),ref,atol=1e-10)
    def test_immutable_and_validation(self):
        op=TensorSketch.create(3,3,8,7);b=BinaryEventSketch(op)
        with self.assertRaises((AttributeError,TypeError)):b._on=()
        with self.assertRaises(ValueError):b._on.setflags(write=True)
        with self.assertRaises(ValueError):b.bind([0,2,0],[1,1,1])
        with self.assertRaises(ValueError):b.bind([0,np.nan,0],[1,1,1])
        with self.assertRaises(ValueError):b.bind([0,0,0],[1,1,1],'bogus')
    def test_prefix_and_stream_nonbinary_accumulation(self):
        op=TensorSketch.create(8,8,16,8);b=BinaryEventSketch(op)
        rng=np.random.default_rng(99)
        a=(rng.random((4,2,8))<.8).astype(float)
        a[0]=0;a[3]=0
        z=stream_window(op,b,a)
        self.assertTrue(z['rebase_current_exact']);self.assertTrue(z['rebase_prefix_exact'])
        self.assertTrue(all(r['current_exact'] and r['prefix_stream_exact'] and r['prefix_shortcut_exact'] for r in z['records']))
        self.assertTrue(z['records'][0]['prefix_noop']);self.assertTrue(z['records'][3]['prefix_noop'])
        self.assertFalse(z['prefix_equals_sum_tick_sketch'])
    def test_single_actual_style_burst_unit_only(self):
        op=TensorSketch.create(8,8,64,8);b=BinaryEventSketch(op)
        a=np.zeros((4,2,8));a[1]=1;a[1,0,1]=0
        z=stream_window(op,b,a)
        self.assertTrue(z['prefix_equals_sum_tick_sketch'])
        self.assertTrue(all(r['lag_nonzero']==0 for r in z['records']))

    def test_minimal_signed_binary_gate(self):
        rng=np.random.default_rng(855)
        for width in (32,64,127,512):
            op=TensorSketch.create(128,128,width,855)
            b=ZeroGateBinarySketch(op)
            self.assertEqual(b.static_bytes,width*8)
            for p in (0.,.1,.5,.95,1.):
                x=(rng.random(128)<p).astype(np.float32)
                y=(rng.random(128)<p).astype(np.uint8)
                ref=op.bind_fast(x,y,'direct')
                for mode in ('active','dense','direct'):
                    v,d=b.ledger(x,y,mode)
                    np.testing.assert_array_equal(v,ref)
                    np.testing.assert_array_equal(v,b.bind(x,y,mode))
                    if not np.any(x):
                        self.assertEqual(d['support_scan_coefficients'],128)
                        self.assertIsNone(d['right_nnz'])
                        self.assertEqual(d['products'],0)
                np.testing.assert_allclose(b.bind(x,y,'fft'),ref,atol=1e-10)
            with self.assertRaises(ValueError):b.bind(np.zeros(128),np.ones(128)*2)

    def test_dtype_stable_dense_zero_control(self):
        from unittest.mock import patch
        from . import tensor_physical_events as module
        actual=module._dense_conv
        dtypes=[]
        def checked(a,b):
            dtypes.append((a.dtype,b.dtype))
            return actual(a,b)
        op=TensorSketch.create(128,128,512,7)
        with patch.object(module,'_dense_conv',checked):
            v=ungated_dense_binary_float64(op,np.zeros(128,dtype=np.float32),np.zeros(128,dtype=np.float32))
            w=ungated_dense_binary_float64(op,np.ones(128,dtype=np.float32),np.zeros(128,dtype=np.float32))
        self.assertEqual(dtypes,[(np.dtype('float64'),np.dtype('float64'))]*2)
        np.testing.assert_array_equal(v,np.zeros(512))
        np.testing.assert_array_equal(w,np.zeros(512))

if __name__=='__main__':unittest.main()
