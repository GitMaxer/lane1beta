import numpy as np
import pytest
from .retentive_weights import protections,quantize,unpack,calibrate_retentive
from .geometry import make_geometry
from .benchmark_geometry import points
from .learned_spectrum import Metric

def test_exact_packed_guard():
    g=make_geometry(8,"bridge");P=protections(g.omega)
    u=np.ones(32)/32;c,ok=quantize(u,P)
    assert ok and c.nbytes==64
    assert np.array_equal(unpack(c,P),u)
    fake=c.copy();fake[0]+=1
    with pytest.raises(ValueError):unpack(fake,P)
    bad=np.full(32,.001);bad[0]=1-bad[1:].sum()
    c,ok=quantize(bad,P)
    assert not ok and np.array_equal(unpack(c,P),u)

def test_retentive_fit_and_packed():
    rng=np.random.default_rng(42);a,b,c,d=points(rng,256),points(rng,256),points(rng,128),points(rng,128)
    m=Metric(np.eye(4),1.2,11);g=make_geometry(11,"bridge");P=protections(g.omega)
    for packed in (False,True):
        w,s=calibrate_retentive(g,a,b,m.similarity(a,b),c,d,m.similarity(c,d),packed=packed)
        assert np.all(P@w.weights>=P.sum(1)/32-1e-10)
        if packed:assert np.all((w.weights*65536).astype(int)==w.weights*65536)
