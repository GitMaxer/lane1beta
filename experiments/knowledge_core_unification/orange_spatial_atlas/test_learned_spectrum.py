import numpy as np
import pytest
from .learned_spectrum import Metric,fit,spectrum
from .benchmark_geometry import points

def test_constrained_law_and_extension():
    rng=np.random.default_rng(42);p=points(rng,256);q=points(rng,256)
    A=np.eye(4);A[0,2]=A[2,0]=.4
    m=Metric(A,1.3,11);v=m.similarity(p,q);r=fit(p,q,v)
    np.testing.assert_allclose(r.A,A,atol=1e-12);assert abs(r.rho-1.3)<1e-12
    a,b=spectrum(r,17,"mixed",64),spectrum(r,17,"mixed",512)
    assert np.array_equal(a.encode(p),b.encode(p)[:,:64])
    assert np.array_equal(a.omega,b.omega[:32])
    with pytest.raises(ValueError):fit(p,p,np.ones(len(p)))

def test_metric_domain():
    rng=np.random.default_rng(17);p=points(rng,100);m=Metric(np.eye(4),2.,11)
    q=p.copy();q[0,0]=2.
    with pytest.raises(ValueError):m.similarity(p,q)
    with pytest.raises(ValueError):fit(p,p,np.zeros(len(p)))
