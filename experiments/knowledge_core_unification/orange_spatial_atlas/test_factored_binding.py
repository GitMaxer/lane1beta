import numpy as np
from .factored_binding import FactoredBinding
from .role_binding import RoleBinding

def test_locality_norm_and_conditional_exact():
    rng=np.random.default_rng(42);z=np.exp(1j*rng.normal(size=(8,3,32)))
    t=np.exp(1j*rng.normal(size=(16,32)))
    for w in ((24,24,16,0),(12,12,12,28),(8,8,8,40),(4,4,8,48),(0,0,0,64)):
        g=FactoredBinding.seeded(99,w);a=g.encode(z);assert np.allclose(np.linalg.norm(a,axis=1),1)
        c=g.bundle(z);n=z.copy();n[0,2]=t[0];b=g.bundle(n)
        assert np.array_equal(c[:sum(w[:2])],b[:sum(w[:2])])
        for role in range(3):
            known={k:z[0,k]for k in range(3)if k!=role}
            q=g.score_query(c,known,role);pred=RoleBinding.real(t)@q
            cand=np.repeat(z[:1],len(t),axis=0);cand[:,role]=t
            raw=g.encode(cand)@c;assert np.allclose(raw-raw[0],pred-pred[0],atol=1e-12)
            assert g.inverse_features(c,known,role).shape==(64,)


def test_invalid_maps_and_batch_refuse():
    import pytest
    with pytest.raises(ValueError):FactoredBinding((24,24,16,0),((0,)*12,(0,)*12,(0,)*8),((),(),()))
    g=FactoredBinding.seeded(2,(12,12,12,28))
    with pytest.raises(ValueError):g.score_query(np.ones((2,64)),{0:np.ones(32),1:np.ones((2,32))},2)
