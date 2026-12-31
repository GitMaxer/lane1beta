import unittest
import numpy as np
from ..y339.relation import fit,centered,drive,perm,transform
class TestRelation(unittest.TestCase):
    def test_exact_binding(self):
        for seed in (23401,23403,23407):
            a=np.zeros((2,128));b=np.zeros_like(a)
            for z in range(2):
                i=drive(seed,'factor','subject','A',z,None);j=drive(seed,'factor','subject','B',z,None);a[z,i]=.7;b[z,j]=.7
            np.testing.assert_array_equal(centered(a,seed,'factor','A'),centered(b,seed,'factor','B'))
            self.assertGreater(np.linalg.norm(centered(a,seed,'factor','A')-centered(b,seed,'factor','B',wrong=True)),.01)
    def test_transform_refuse_and_fit(self):
        a=np.zeros((8,8,4))
        for j in range(8):
            for i in ((j+k)%8 for k in range(4)):a[j,i]=[1,.1,.3,.6]
        T=dict(dest=list(reversed(range(8))),triangle=[[2,0,1]]*8);b=np.array([transform(x.ravel(),T) for x in a])
        self.assertEqual(fit(a,b),T);self.assertIsNone(fit(np.zeros_like(a),np.zeros_like(a)))
if __name__=='__main__':unittest.main()
