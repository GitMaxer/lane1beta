import numpy as np
from hashlib import sha256
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from .lazy_candidate_read import stream_top,dense_top

def test_full_stream_and_tie():
    rng=np.random.default_rng(42);bins=np.array([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(31)])
    bins[12]=bins[3]
    src=CanonicalPhaseSource(bins,sha256(b"generation").hexdigest(),64)
    t=RoleBinding.real(src.rows(np.arange(len(bins))));q=t[[3,4,30]]
    a=dense_top(t,q)
    for chunk in (1,7,30):
        b=stream_top(src,q,width=64,chunk=chunk)
        assert np.array_equal(a.winner,b.winner)and np.array_equal(a.unique,b.unique)
        np.testing.assert_allclose(a.score,b.score,atol=2e-6,rtol=0)
        assert not b.unique[0] and b.winner[0]==3

def test_direct_prefix_from_full_source():
    rng=np.random.default_rng(42);bins=np.array([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(51)])
    src=CanonicalPhaseSource(bins,sha256(b"generation").hexdigest(),512)
    q=RoleBinding.real(src.rows([4,8],view_width=64))
    assert np.array_equal(src.rows([4,8],view_width=64),src.rows([4,8])[:,:32])
    a=stream_top(src,q,width=64,direct_prefix=False)
    b=stream_top(src,q,width=64,direct_prefix=True)
    assert np.array_equal(a.winner,b.winner)and np.array_equal(a.score,b.score)
