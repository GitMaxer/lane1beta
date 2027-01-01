import unittest
import numpy as np
from .tensor_sketch import TensorSketch
from .tensor_physical_events import ZeroGateBinarySketch
from .native_event_sidecar_speed import DenseBinarySidecar,_sidecar_ledger,source_ids,SEEDS

class SidecarTests(unittest.TestCase):
    def test_strong_dense_gate_parity(self):
        rng=np.random.default_rng(61)
        op=TensorSketch.create(128,128,512,61)
        a,b=DenseBinarySidecar(op),ZeroGateBinarySketch(op)
        for p,q in ((0,0),(0,1),(1,0),(.1,.8),(.95,.95),(1,1)):
            x=(rng.random(128)<p).astype(np.float32);y=(rng.random(128)<q).astype(np.float32)
            pin=x.tobytes(),y.tobytes()
            ref=a.bind(x,y);got=b.bind(x,y,'dense')
            np.testing.assert_array_equal(ref,got)
            self.assertEqual(ref.tobytes(),got.tobytes())
            self.assertEqual(pin,(x.tobytes(),y.tobytes()))
            n,m=int(np.count_nonzero(x)),int(np.count_nonzero(y))
            _,ledger=b.ledger(x,y,'dense')
            expected=_sidecar_ledger('zero_gate',n,m,128,128,512)
            self.assertEqual(ledger['products'],expected['products'])
            self.assertEqual(ledger['source_hash_terms'],expected['hash_terms'])
            self.assertEqual(ledger['support_scan_coefficients'],expected['support_scan_coefficients'])
            self.assertEqual(ledger['mode'],expected['selected'])
    def test_source_disjoint(self):
        ids=source_ids()
        self.assertEqual(ids.shape,(len(SEEDS),30))
        self.assertEqual(len(np.unique(ids)),ids.size)
        self.assertEqual(len(np.intersect1d(ids,source_ids('preliminary'))),0)
    def test_dense_reject_nonbinary(self):
        op=TensorSketch.create(128,128,512,61)
        with self.assertRaises(ValueError):DenseBinarySidecar(op).bind(np.zeros(128),np.ones(128)*2)

    def test_dense_count_dtype_normalized(self):
        from unittest.mock import patch
        from . import native_event_sidecar_speed as module
        actual=module._dense_conv
        types=[]
        def checked(a,b):
            types.append((a.dtype,b.dtype));return actual(a,b)
        op=TensorSketch.create(128,128,512,61)
        with patch.object(module,'_dense_conv',checked):
            DenseBinarySidecar(op).bind(np.zeros(128),np.zeros(128))
            DenseBinarySidecar(op).bind(np.zeros(128),np.ones(128))
        self.assertEqual(types,[(np.dtype('float64'),np.dtype('float64'))]*2)

if __name__=='__main__':unittest.main()
