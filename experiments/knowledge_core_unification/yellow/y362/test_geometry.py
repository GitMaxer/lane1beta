import unittest
import numpy as np
from ..y360.monotone import update
from .geometry import fused,Repair
class Tests(unittest.TestCase):
    def test_exact_fused_and_qr_rank_fallback(self):
        X=np.array([[1.,0.,0.],[.6,.8,0.],[1.,0.,0.],[.6,.8,1e-12],[0.,0.,1.]])
        X/=np.linalg.norm(X,axis=1)[:,None]
        Y=np.array([[.2,1.],[.3,.4],[-.2,1.],[.3,.4],[.6,.9]])
        M=np.zeros((3,2));N=M.copy();history=[];targets=[];r=Repair(3,2)
        for x,y in zip(X,Y):
            M,_=update(M,x,y,history,targets);N,_=fused(N,x,y,history,targets);r.add(x,y)
            np.testing.assert_array_equal(M,N);np.testing.assert_allclose(M,r.M,atol=1e-10,rtol=0.)
            history.append(x);targets.append(y)
        self.assertGreater(r.qr,0);self.assertGreater(r.svd,0)
if __name__=='__main__':unittest.main()
