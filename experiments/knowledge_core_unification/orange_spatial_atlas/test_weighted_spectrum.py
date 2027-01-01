import numpy as np
import pytest
from .geometry import make_geometry
from .learned_spectrum import Metric,spectrum
from .weighted_spectrum import WeightedGeometry,calibrate,fit_band
from .benchmark_geometry import points

def test_weighted_fit_nested_prefix_and_transport():
    rng=np.random.default_rng(42);m=Metric(np.eye(4),1.2,11)
    a,b,c,d=points(rng,128),points(rng,128),points(rng,64),points(rng,64)
    k=m.similarity(a,b);l=m.similarity(c,d)
    g=spectrum(m,21,"dense")
    h=spectrum(m,21,"dense",256)
    w,s=calibrate(g,a,b,k,c,d,l);v,t=calibrate(h,a,b,k,c,d,l)
    assert np.array_equal(w.weights,v.weights[:32])
    assert np.array_equal(w.encode(a),v.encode(a)[:,:64])
    assert np.all(w.weights[:5]>=.005-1e-14)
    np.testing.assert_allclose(np.sum(w.encode(a)*w.encode(b),axis=1),w.kernel(a,b),atol=2e-15)
    target=a.copy();target[:,0]*=.8;move=np.array([.1,0,0,0,0])
    x=w.encode(target);y=w.rotate(x,move)
    np.testing.assert_allclose(y,w.encode(target+move),atol=2e-15)
    assert np.array_equal(x[:,(~g.support(move)).repeat(2)],y[:,(~g.support(move)).repeat(2)])
    assert np.all(w.lower_chord(a,b)<=np.linalg.norm(w.encode(a)-w.encode(b),axis=1)+1e-12)
    assert w.id!=v.id

def test_validation():
    g=make_geometry(7)
    with pytest.raises(ValueError):WeightedGeometry(g,np.ones(32))
    with pytest.raises(ValueError):WeightedGeometry(g,np.r_[0,np.ones(31)/31])
    with pytest.raises(ValueError):fit_band(np.ones((10,32))*2,np.ones(10))
