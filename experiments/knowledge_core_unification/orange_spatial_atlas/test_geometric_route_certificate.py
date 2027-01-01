import numpy as np
import pytest
from .adaptive_atlas_bands import MedianTree
from .geometric_route_certificate import possible_leaves

def test_conservative_true_leaf_coverage():
    rng=np.random.default_rng(42);x=rng.normal(size=(128,64));tree=MedianTree.fit(x,4)
    for a in x:
        for eps in (0.,.1,1.,8.):
            d=rng.normal(size=64);d*=eps/max(np.linalg.norm(d),1e-15)
            z=possible_leaves(tree,a+d,eps)
            assert int(tree.route(a))in z
    with pytest.raises(ValueError):possible_leaves(tree,x[0],-1)
    with pytest.raises(ValueError):possible_leaves(tree,np.full(64,np.nan),1)
