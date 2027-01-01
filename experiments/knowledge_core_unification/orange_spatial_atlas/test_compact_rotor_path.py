import numpy as np
import pytest
from .temporal_rotor_path import TemporalRotorPath
from .compact_rotor_path import pack_rotor,unpack_rotor,pack_path,unpack_path,path_bound

def test_sign_roundtrip_and_path_bound():
    a=np.array([-.8,.6,0,0]);b=unpack_rotor(pack_rotor(a))
    assert np.dot(a,b)>.99999999
    assert np.dot(-a,unpack_rotor(pack_rotor(-a)))>.99999999
    d=np.random.default_rng(42).normal(size=(128,3))*.11
    p=TemporalRotorPath.encode(d);blob=pack_path(p);q=unpack_path(blob)
    v=np.array([.4,.5,.6]);bound=path_bound(p,q)
    assert len(blob)==180 and p.counts==q.counts
    assert np.linalg.norm(q.apply(v)-p.apply(v))<=bound*np.linalg.norm(v)+1e-12
    with pytest.raises(ValueError):unpack_path(blob[:-1]+bytes([blob[-1]^1]))
    with pytest.raises(ValueError):unpack_rotor(bytes([8])+b"\x00"*6)
