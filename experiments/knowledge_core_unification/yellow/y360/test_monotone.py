import unittest
import numpy as np
from ..y334.secant import step
from ..y332.geometry import old_span
from .monotone import update
class Tests(unittest.TestCase):
    def test_equal_dose_repair(self):
        M=np.zeros((2,1));x=np.array([.6,.8]);y=np.array([1.]);old=[np.array([1.,0.])];labels=[np.array([.5])]
        baseline,_=step(M,x,y,old_span(old,2),2)
        got,r=update(M,x,y,old,labels)
        self.assertGreater(r['repaired'],0);self.assertLess(abs(float((old[0]@got)[0])-.5),.5)
        self.assertLessEqual(np.linalg.norm(got-M),np.linalg.norm(baseline-M)+1e-10)
        np.testing.assert_allclose(x@got,y,atol=1e-12,rtol=0.)
    def test_opposed_repair_reverts(self):
        M=np.zeros((2,1));x=np.array([-.6,.8]);y=np.array([1.]);old=[np.array([1.,0.])];labels=[np.array([.5])]
        baseline,_=step(M,x,y,old_span(old,2),2);got,r=update(M,x,y,old,labels)
        np.testing.assert_array_equal(got,baseline);self.assertEqual(r['repaired'],0)
    def test_inconsistent_old_rows_protected(self):
        M=np.zeros((2,1));x=np.array([.6,.8]);y=np.array([1.]);old=[np.array([1.,0.]),np.array([1.,0.])];labels=[np.array([.5]),np.array([-.2])]
        baseline,_=step(M,x,y,old_span(old,2),2);got,r=update(M,x,y,old,labels)
        np.testing.assert_array_equal(got,baseline);self.assertEqual(r['fallback'],1)
if __name__=='__main__':unittest.main()
