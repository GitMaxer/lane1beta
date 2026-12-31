import unittest
import numpy as np
from .phase import Model,evaluate,ANCHORS
class TestPhase(unittest.TestCase):
    def fixture(self):
        r=np.random.default_rng(42);rows=[]
        for part,n in (('fit',12),('val',8),('gaincal',8),('held',8)):
            for i in range(n):
                q=r.normal(size=8);u=r.normal(size=4)
                for g in (ANCHORS if part in ('fit','val') else (.4,.5,.6,.7)[i%4:i%4+1]):
                    z=[q]
                    for j in range(7):z.append(z[-1]*([1.3,1.2,.64][j%3]))
                    rows.append(dict(split=part,source=f'{part}:{i}',gain=g,z=np.stack(z),input=u))
        return rows
    def test_periodic_model(self):
        r=evaluate(self.fixture());self.assertEqual(r['status'],'diagnostic')
        self.assertLess(r['results']['phase']['held']['rollout']['mse'],r['results']['stationary']['held']['rollout']['mse'])
        self.assertEqual(evaluate(self.fixture()[:-1])['status'],'phase_refused')
    def test_no_future_fit_or_rollout(self):
        rows=[r for r in self.fixture() if r['split']=='fit'];a=Model(rows,'phase',.1)
        mod=[{**r,'z':r['z'].copy()} for r in rows]
        for r in mod:r['z'][6:]+=1e6
        b=Model(mod,'phase',.1)
        for k in a.params:
            np.testing.assert_array_equal(a.params[k][0],b.params[k][0]);np.testing.assert_array_equal(a.params[k][1],b.params[k][1])
        q=rows[0];p=a.predict(q);x={**q,'z':q['z'].copy()};x['z'][1:]+=1e5
        np.testing.assert_array_equal(a.predict(x),p)
if __name__=='__main__':unittest.main()
