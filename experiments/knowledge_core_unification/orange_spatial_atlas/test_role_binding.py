import numpy as np
import pytest
from .role_binding import RoleBinding,phases

def test_conjunction_and_order():
    rng=np.random.default_rng(42);z=np.exp(1j*rng.normal(size=(2,3,32)));b=RoleBinding.seeded(44)
    v=b.bind(z[0]);q=b.query(v,{0:z[0,0],1:z[0,1]},2)
    np.testing.assert_allclose(q,z[0,2],atol=1e-14)
    s=z.copy();s[:,2]=s[::-1,2]
    assert np.linalg.norm(b.bundle(z)-b.bundle(s))>.1
    assert np.allclose(z.sum(0),s.sum(0))
    with pytest.raises(ValueError):phases(np.zeros(64))
    with pytest.raises(ValueError):b.query(v,{0:z[0,0]},2)
