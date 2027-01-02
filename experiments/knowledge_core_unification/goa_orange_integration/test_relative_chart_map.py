import numpy as np
import pytest
from .relative_chart_map import fit_relative_family,group_center

def test_relative_chart_invariant_to_actor_origin_and_no_full_position():
    rng=np.random.default_rng(6977);groups=np.repeat(np.arange(12),8);latent=rng.normal(size=(len(groups),4));R=np.linalg.qr(rng.normal(size=(4,4)))[0]
    x=latent+rng.normal(size=(12,4))[groups]*3;y=latent@R+rng.normal(size=(12,4))[groups]*3
    (rel,),_=fit_relative_family(x,y,groups,ranks=(4,))
    (other,),_=fit_relative_family(x+rng.normal(size=(12,4))[groups],y+rng.normal(size=(12,4))[groups],groups,ranks=(4,))
    a,b=x[:7],x[1:8];truth=np.diff(latent[:8],axis=0)@R
    np.testing.assert_allclose(rel.displacement(a,b)@rel.map.Q,truth,atol=1e-10)
    np.testing.assert_allclose(other.displacement(a,b)@other.map.Q,truth,atol=1e-10)
    assert not hasattr(rel,'predict') and not rel.execution_permitted
    with pytest.raises(ValueError):group_center(x,np.arange(len(x)))
