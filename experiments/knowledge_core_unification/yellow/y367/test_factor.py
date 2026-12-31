import unittest
import numpy as np
from ..y360.monotone import update
from .factor import Factor
class Tests(unittest.TestCase):
    def test_factor_correction_and_rank_fallback(self):
        X=np.array([[1.,0.,0.],[.6,.8,0.],[1.,0.,0.],[0.,0.,1.]])
        Y=np.array([[.2,1.],[.3,.4],[-.2,1.],[.6,.9]])
        M=np.zeros((3,2));f=Factor(3,2);history=[];targets=[]
        for i,(x,y) in enumerate(zip(X,Y)):
            M,a=update(M,x,y,history,targets);b=f.add(x,y)
            np.testing.assert_allclose(M,f.dense,atol=1e-10,rtol=0.);self.assertEqual(a['repaired'],b['repaired'])
            if i==1:self.assertIsNone(f._dense)
            history.append(x);targets.append(y)
        self.assertIsNotNone(f._dense);self.assertGreater(f.factor_steps,0);self.assertGreater(f.dense_steps,0)
        np.testing.assert_allclose(X@M,f.predict(X),atol=1e-10,rtol=0.)
if __name__=='__main__':unittest.main()
