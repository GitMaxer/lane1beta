import numpy as np
import pytest
from .temporal_rotor_path import TemporalRotorPath,product
from .local_rotors import act

def test_local_source_path_and_prefix():
    rng=np.random.default_rng(42);d=rng.normal(size=(101,3))*.11
    p=TemporalRotorPath.encode(d);v=rng.normal(size=3)
    np.testing.assert_allclose(p.apply(v),act(product(d),v),atol=2e-14)
    np.testing.assert_allclose(p.undo(p.apply(v)),v,atol=2e-14)
    blocks=np.array_split(d,16);blocks[3]=blocks[3][::-1].copy()
    q=p.revise_segment(3,blocks[3]);r=TemporalRotorPath.encode(np.concatenate(blocks))
    assert np.array_equal(q.segments,r.segments)
    assert np.array_equal(q.segments[np.arange(16)!=3],p.segments[np.arange(16)!=3])
    with pytest.raises(ValueError):p.revise_segment(3,blocks[3][:-1])

def test_empty_slots_have_identity():
    p=TemporalRotorPath.encode(np.zeros((3,3)));assert sum(p.counts)==3
    assert np.array_equal(p.endpoint(),[1.,0.,0.,0.])
    with pytest.raises(ValueError):TemporalRotorPath.encode(np.empty((0,3)))
