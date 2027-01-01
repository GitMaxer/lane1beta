import numpy as np
import pytest
from hashlib import sha256
from .lazy_phase_source import CanonicalPhaseSource
from .quantized_phase_read import AngularCode,certified_top
from .lazy_candidate_read import stream_top
from .role_binding import RoleBinding

def test_full_shortlist_tie_and_foreign_source():
    rng=np.random.default_rng(42);bins=np.array([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(71)])
    bins[12]=bins[3]
    src=CanonicalPhaseSource(bins,sha256(b"generation").hexdigest(),512)
    q=RoleBinding.real(src.rows([3,5,8],view_width=64));exact=stream_top(src,q,width=64,direct_prefix=True)
    for bits in (8,16):
        code=AngularCode(src,bits);result,s=certified_top(src,code,q,width=64,chunk=11)
        assert np.array_equal(exact.winner,result.winner)and np.array_equal(exact.unique,result.unique)
        np.testing.assert_allclose(exact.score,result.score,atol=2e-6,rtol=0)
        assert not result.unique[0] and result.winner[0]==3
        with pytest.raises(ValueError):certified_top(CanonicalPhaseSource(bins,sha256(b"other").hexdigest(),512),code,q,width=64)
