import unittest
import numpy as np
from .model import Data,encode_data,decode,seal,proposal,invalidate
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_direct_pair_compression_jan01.model import pair_code
class Tests(unittest.TestCase):
    def data(self):return Data(0,pair_code(2,3),1,True,65535,0,0,0,5e-8,bytes(32),bytes(32),bytes(32),np.zeros(16,dtype='<u2'),np.full(16,123,dtype='u1'),np.array([[.03,.02,.01,.04],[.01,-.02,.03,-.01]],dtype='<f4'),np.linspace(0,1,16,dtype='<f4').reshape(16,1),{},{},{})
    def set(self,s,k,c):
        mode,packed,beta,p=c
        if mode=='escape':s.patches[k]=packed.astype('<f4').tobytes();s.escaped|=1<<k
        elif mode.startswith('residual'):
            lat,vals,new=packed;s.latents[k]=lat
            if new is not None:j,v=new;s.directions[j]=v;s.values[j]={}
            for j,v in vals.items():
                s.values[j][k]=v
                if j==0:s.m0|=1<<k
                else:s.m1|=1<<k
    def test_two_independent_measured_directions_sparse_and_retire(self):
        s=self.data();lib=Lib();A=np.eye(4);D=np.eye(4);meta=dict(fit=4,cal=4,guard=4,spans={'guard':{'ok':True}});b=s.core[0].astype(float);d=s.core[1].astype(float);n=np.linalg.svd(d.reshape(1,4),full_matrices=True)[2][1:]*.03
        def data(beta):y=.5+A@beta;return (D,4,(A,y,np.eye(4)),(A,y,np.eye(4)),(A,y,np.eye(4)))
        for k,beta,expected in [(1,b+.31*d+.8*n[0],'residual-new'),(2,b+.61*d+.2*n[1],'residual-new'),(3,b+.4*d+.5*n[0]+.7*n[1],'residual-reuse')]:
            prev=np.asarray([s.coefficients(j)for j in range(16)]);old={j:v.tobytes()for j,v in s.directions.items()};cs,attempt=proposal(lib,s,k,data(beta),meta);self.assertTrue(cs,attempt);c=cs[0];self.assertEqual(c[0],expected);self.set(s,k,c);np.testing.assert_allclose(s.coefficients(k),beta,rtol=0,atol=5e-8);np.testing.assert_array_equal(prev[np.arange(16)!=k],np.asarray([s.coefficients(j)for j in range(16)])[np.arange(16)!=k]);self.assertTrue(all(s.directions[j].tobytes()==v for j,v in old.items()))
        self.assertEqual(len(s.directions),2);self.assertIn(3,s.values[0]);self.assertIn(3,s.values[1]);raw=seal(lib,s);q=decode(raw);self.assertEqual(raw,encode_data(q));v=q.directions[1].tobytes();invalidate(q,1);self.assertIn(0,q.directions);invalidate(q,3);self.assertNotIn(0,q.directions);self.assertEqual(q.directions[1].tobytes(),v)
        cs,_=proposal(lib,s,4,data(b+.4*d+.8*n[2]),meta);self.assertEqual(cs[0][0],'escape')
    def test_deferred_single_first_raw(self):
        s=self.data();lib=Lib();A=np.eye(4);b=s.core[0].astype(float);d=s.core[1].astype(float);n=np.linalg.svd(d.reshape(1,4),full_matrices=True)[2][1:]*.03;beta=b+.4*d+n[0];y=.5+A@beta;data=(A,4,(A,y,A),(A,y,A),(A,y,A));meta=dict(fit=4,cal=4,guard=4,spans={'guard':{'ok':True}})
        c,_=proposal(lib,s,1,data,meta,max_bases=1,defer_first=True);self.assertEqual(c[0][0],'escape');self.set(s,1,c[0]);c,_=proposal(lib,s,2,data,meta,max_bases=1,defer_first=True);self.assertEqual(c[0][0],'residual-new')
if __name__=='__main__':unittest.main()
