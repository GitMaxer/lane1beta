import unittest
import numpy as np
from .batch import permutation,projection,read
from ..y344.project import project
from ..y339.relation import transform
class TestBatch(unittest.TestCase):
    def test_projection_and_permutation(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(500,32))*3;T=dict(dest=list(reversed(range(8))),triangle=[[2,0,1]]*8)
        np.testing.assert_array_equal(x[:,permutation(T)],np.stack([transform(v,T) for v in x]))
        np.testing.assert_allclose(projection(x),np.stack([project(v) for v in x]),atol=1e-12,rtol=0.)
    def test_refusal(self):
        x=np.eye(256)[:2];M=np.ones((256,32));Q=np.eye(256)[:,:1];T=dict(dest=list(range(8)),triangle=[[0,1,2]]*8)
        out,mask,rho=read(x,np.zeros(256),M,Q,T);np.testing.assert_array_equal(mask,[True,False]);np.testing.assert_array_equal(out[1],0.)
if __name__=='__main__':unittest.main()
