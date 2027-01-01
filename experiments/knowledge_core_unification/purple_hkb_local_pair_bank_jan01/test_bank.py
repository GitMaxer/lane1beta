import unittest,copy,pickle
from types import SimpleNamespace
from dataclasses import replace
from ..purple_hkb_fast_tape_jan01.tape import Chain
import numpy as np
from .model import Data,encode_data,decode,bucket,upper,MAX_SERIAL,certificate,seal,categorized
from .gate import Handle,_issue_handle
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_direct_pair_compression_jan01.model import pair_code
class Tests(unittest.TestCase):
    def data(self):
        return Data(0,pair_code(2,3),1,True,65535,0,5e-8,bytes(32),bytes(32),bytes(32),np.zeros(16,dtype='<u2'),np.full(16,123,dtype='u1'),np.array([[.03,.02,.01,.04],[.01,-.02,.03,-.01]],dtype='<f4'),np.linspace(0,1,16,dtype='<f4').reshape(16,1),{})
    def test_exact_packed_locality_escape_and_serial(self):
        lib=Lib();s=self.data();raw=seal(lib,s);v=decode(raw);self.assertEqual(raw,encode_data(v));old=np.asarray([v.coefficients(k)for k in range(16)]);v.serial[3]+=1;v.latents[3]=.81;v.patches[3]=np.array([.1,.2,.3,.4],dtype='<f4').tobytes();v.escaped|=1<<3;q=decode(seal(lib,v));new=np.asarray([q.coefficients(k)for k in range(16)]);np.testing.assert_array_equal(old[np.arange(16)!=3],new[np.arange(16)!=3]);self.assertEqual(q.serial[3],1);self.assertEqual(len(seal(lib,q))-len(raw),16)
        q.active&=~(1<<3);q.escaped&=~(1<<3);q.patches.pop(3);q.bounds[3]=0;self.assertEqual(len(seal(lib,q)),len(raw));self.assertFalse(q.active_at(3));self.assertEqual(q.serial[3],1)
    def test_uncertainty_bucket_conservative(self):
        for v in np.linspace(0,1e-6,1000):self.assertGreaterEqual(upper(bucket(v)),v)
    def test_handle_requires_owner_issuer_and_no_copy(self):
        class Owner:
            def handle_current(self,h):return False
        o=Owner();token=object();h=_issue_handle(o,16,2,token);self.assertFalse(h.current())
        with self.assertRaises(ValueError):Handle(object(),o,16,2,token)
        with self.assertRaises(TypeError):copy.copy(h)
        with self.assertRaises(TypeError):pickle.dumps(h)
    def test_exact_category_receipt_diff_and_duplicate_refusal(self):
        a=Chain('a',('a0','a1','a2'),(0,0,0,0,0,0),'fit',(.2,None,None),('g0','g1'),bytes(32));b=Chain('b',('b0','b1','b2'),(1,0,0,1,0,0),'validate',(.2,None,None),('g2','g3'),bytes([1])*32)
        def tape(a,b):return SimpleNamespace(roots=(SimpleNamespace(chain=None,left=SimpleNamespace(chain=a),right=SimpleNamespace(chain=b)),))
        x=categorized(tape(a,b),pair_code(2,3));y=categorized(tape(a,replace(b,receipt_proof=bytes([2])*32)),pair_code(2,3));self.assertEqual([k for k in range(16)if x[k]!=y[k]],[1])
        with self.assertRaises(ValueError):categorized(tape(a,replace(b,cell=a.cell)),pair_code(2,3))
if __name__=='__main__':unittest.main()
