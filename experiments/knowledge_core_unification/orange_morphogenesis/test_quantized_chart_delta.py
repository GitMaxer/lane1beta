import unittest,numpy as np
from .reliable_chart_delta import principal_delta
from .quantized_chart_delta import quantized_candidate
class QuantizedChartTest(unittest.TestCase):
    def test_operator_certificate_and_exact_fallback(self):
        rng=np.random.default_rng(42);u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));d=principal_delta(u,v).select([0,2,4,6])
        x=rng.normal(size=(64,47));z=d.project(x,u)
        q,r=quantized_candidate(d,u,bits=16,epsilon=.001);self.assertTrue(r['admitted'])
        y=q.project(x,u);bound=r['operator_error']*np.linalg.norm(x,axis=1)
        self.assertTrue(np.all(np.linalg.norm(y-z,axis=1)<=bound+1e-12))
        P=q.project(np.eye(47),u);np.testing.assert_allclose(P@P,P,atol=1e-12);self.assertAlmostEqual(float(np.trace(P)),14.,places=9)
        q,r=quantized_candidate(d,u,bits=8,epsilon=0.)
        self.assertFalse(r['admitted']);self.assertIs(q,d);np.testing.assert_array_equal(q.project(x,u),z)
