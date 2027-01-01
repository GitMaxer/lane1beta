import gc,weakref,unittest
import numpy as np
import torch
from .tensor_sketch import TensorSketch
from .native_event_bridge_fast import NativeEventBridge,source_ids

class NativeEventBridgeTests(unittest.TestCase):
    def setUp(self):
        self.b=NativeEventBridge(TensorSketch.create(128,128,512,7))
    def test_view_exact_no_retention(self):
        rng=np.random.default_rng(7)
        for p,q in ((0,0),(0,1),(.1,.6),(.95,.95),(1,1)):
            a=(rng.random((2,1,128))<np.array([p,q])[:,None,None]).astype(np.float32)
            t=torch.from_numpy(a.copy());pin=t.numpy().tobytes()
            ref,_=self.b.execute(t,'dense_copy',immediate=True)
            v,r=self.b.execute(t,'gate_view',immediate=True)
            self.assertEqual(r.path,'cpu_view');self.assertEqual(r.copied_host_bytes,0)
            self.assertEqual(ref.tobytes(),v.tobytes());self.assertEqual(pin,t.numpy().tobytes())
            self.assertFalse(np.shares_memory(v,t.numpy()))
            old=v.tobytes();t.zero_();self.assertEqual(old,v.tobytes())
            w=weakref.ref(t);del t;gc.collect();self.assertIsNone(w())
    def test_strided_and_contract_fallback(self):
        backing=torch.ones((2,1,256),dtype=torch.float32)
        t=backing[:,:,::2]
        ref,_=self.b.execute(t,'dense_copy',immediate=True)
        v,r=self.b.execute(t,'gate_view',immediate=True)
        self.assertEqual(r.path,'fallback_copy');self.assertEqual(r.fallback_reason,'noncontiguous')
        self.assertEqual(v.tobytes(),ref.tobytes())
        v,r=self.b.execute(t.contiguous(),'gate_view',immediate=False)
        self.assertEqual(r.path,'fallback_copy');self.assertEqual(r.fallback_reason,'immediate_contract_unavailable')
    def test_bfloat16_validation_and_invalid_zero(self):
        t=torch.ones((2,1,128),dtype=torch.bfloat16)
        ref,_=self.b.execute(t,'dense_copy',immediate=True)
        v,r=self.b.execute(t,'gate_view',immediate=True)
        self.assertEqual(r.path,'fallback_copy');self.assertEqual(r.fallback_reason,'numpy_dtype_unsupported')
        self.assertEqual(v.tobytes(),ref.tobytes())
        t[0].zero_();t[1,0,0]=2
        for mode in ('dense_copy','gate_copy','gate_view','torch_zero'):
            with self.assertRaises(ValueError):self.b.execute(t,mode,immediate=True)
        t=t.float()
        with self.assertRaises(ValueError):self.b.execute(t,'torch_zero',immediate=True)
    def test_torch_zero_and_shapes(self):
        t=torch.zeros((2,1,128));t[1]=1
        v,r=self.b.execute(t,'torch_zero',immediate=True)
        self.assertEqual(r.path,'torch_zero');np.testing.assert_array_equal(v,np.zeros(512))
        with self.assertRaises(ValueError):self.b.execute(torch.zeros(2,128),'gate_view',immediate=True)
        with self.assertRaises(ValueError):self.b.execute(torch.zeros(2,1,128,dtype=torch.complex64),'gate_view',immediate=True)
        with self.assertRaises(ValueError):self.b.execute(torch.zeros(2,1,128,device='meta'),'gate_view',immediate=True)
    def test_new_source_ids(self):
        a=source_ids();self.assertEqual(a.shape,(2,30));self.assertEqual(len(np.unique(a)),a.size)

if __name__=='__main__':unittest.main()
