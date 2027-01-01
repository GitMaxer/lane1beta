import numpy as np
from .chart import chart,predict

def test_orthogonal_chart_consistency():
 rng=np.random.default_rng(42);a=rng.normal(size=(8,12));b=rng.normal(size=(4,12));q,_=np.linalg.qr(rng.normal(size=(12,12)));s,r=chart(a,b);t,v=chart(a@q,b@q);np.testing.assert_allclose(s,t,atol=1e-12);assert abs(r-v)<1e-12

def test_zero_gram_mean():
 c,r=chart(np.zeros((8,3)),np.ones((4,3)));assert not c.any() and r==0
 y=np.arange(24.).reshape(8,3);np.testing.assert_array_equal(predict(c,y),np.broadcast_to(y.mean(0),(4,3)))
