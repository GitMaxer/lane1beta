import numpy as np
import pytest
from .geometry import make_geometry
from .factor_manifold import FactorManifold
def test_exact_local_recompute_matches_full():
    g=make_geometry(12,'local');m=FactorManifold(g);assert len(m.parts)==3
    r=np.random.default_rng(42);c=g.encode([.5,-.4,.2,.3,1.2])+r.normal(size=64)*.03
    z=m.project(c);mask=g.support([.1,0,0,0,0]).repeat(2);q=c.copy();q[mask]+=.03
    p=m.update(z,q);full=m.project(q)
    assert p.recomputed==1 and np.array_equal(p.code,full.code)and np.array_equal(p.code[~m.base.geometry.support([1,1,0,0,0]).repeat(2)],z.code[~m.base.geometry.support([1,1,0,0,0]).repeat(2)])
    assert np.array_equal(m.update(p,q).code,p.code)
    assert m.update(p,q).recomputed==0
    with pytest.raises(ValueError):FactorManifold(make_geometry(13,'local')).update(z,q)
