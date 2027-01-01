import numpy as np
import pytest
from .geometry import make_geometry
from .manifold_cleanup import ManifoldCleanup

def test_anchor_project_torus_and_refusal():
    g=make_geometry(12,'local');m=ManifoldCleanup(g)
    x=np.array([.3,-.4,.7,.2,3.10]);c=g.encode(x)
    assert np.allclose(m.anchor(c),x,atol=1e-12)
    z=m.project(c);assert np.allclose(z.code,c,atol=1e-9)and not z.authority and not z.execution_permitted
    q=c+np.random.default_rng(42).normal(size=64)*.03
    z=m.project(q)
    assert np.linalg.norm(z.code-c)<np.linalg.norm(q-c)
    assert np.allclose(np.linalg.norm(m.torus(q).reshape(-1,2),axis=1),g.amplitude)
    with pytest.raises(ValueError):m.project(np.full(64,np.nan))
