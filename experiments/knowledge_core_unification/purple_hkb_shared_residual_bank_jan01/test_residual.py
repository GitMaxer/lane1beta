import unittest
import numpy as np
from .model import Data,encode_data,decode,seal,proposal,invalidate,bucket
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_direct_pair_compression_jan01.model import pair_code
class Tests(unittest.TestCase):
    def data(self):return Data(0,pair_code(2,3),1,True,65535,0,0,5e-8,bytes(32),bytes(32),bytes(32),np.zeros(16,dtype='<u2'),np.full(16,123,dtype='u1'),np.array([[.03,.02,.01,.04],[.01,-.02,.03,-.01]],dtype='<f4'),np.linspace(0,1,16,dtype='<f4').reshape(16,1),{},None,{})
    def test_exact_residual_path_and_retirement(self):
        lib=Lib();s=self.data();raw=seal(lib,s);v=decode(raw);old=np.asarray([v.coefficients(k)for k in range(16)]);v.residual=np.array([.1,.2,-.3,.4],dtype='<f4');v.resvalues[3]=np.float32(.1).tobytes();v.resmask=1<<3;q=decode(seal(lib,v));new=np.asarray([q.coefficients(k)for k in range(16)]);np.testing.assert_array_equal(old[np.arange(16)!=3],new[np.arange(16)!=3]);self.assertEqual(len(seal(lib,q))-len(raw),20)
        q.resvalues[5]=np.float32(.2).tobytes();q.resmask|=1<<5;direction=q.residual.tobytes();invalidate(q,3);self.assertEqual(q.residual.tobytes(),direction);invalidate(q,5);self.assertIsNone(q.residual);self.assertFalse(q.resvalues);self.assertEqual(len(seal(lib,q)),len(raw))
    def test_measured_shared_direction_and_out_of_plane_escape(self):
        s=self.data();lib=Lib();A=np.eye(4);D=np.eye(4);meta=dict(fit=4,cal=4,guard=4,spans={'guard':{'ok':True}})
        b=s.core[0].astype(float);d=s.core[1].astype(float);n=np.array([.03,.01,-.01,.04]);n=n-d*(n@d)/(d@d)
        def data(beta):y=.5+A@beta;return (D,4,(A,y,np.eye(4)),(A,y,np.eye(4)),(A,y,np.eye(4)))
        for k,beta,expected in [(1,b+.31*d+.8*n,'residual-new'),(2,b+.61*d+.2*n,'residual-reuse')]:
            c,attempts=proposal(lib,s,k,data(beta),meta);self.assertIsNotNone(c,attempts);mode,packed,out,p=c;self.assertEqual(mode,expected);lat,val,vec=packed;s.latents[k]=lat;s.resvalues[k]=val;s.resmask|=1<<k
            if vec is not None:s.residual=vec
            np.testing.assert_allclose(s.coefficients(k),beta,rtol=0,atol=5e-8)
        vec=s.residual.tobytes();other=np.linalg.svd(np.stack((d,n)),full_matrices=True)[2][2]*.03;c,attempts=proposal(lib,s,4,data(b+.4*d+other),meta);self.assertEqual(c[0],'escape');self.assertEqual(s.residual.tobytes(),vec)
if __name__=='__main__':unittest.main()
