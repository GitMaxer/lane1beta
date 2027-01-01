"""Detached mathematical contracts; actual physical receipts separate."""
import numpy as np
from .native_operator_transport import tangent_basis,learn_lifts,cka,gram
from .native_operator import combine

def test_transport_isometry_common_cal_tangent_gram_and_matched_sham():
    rng=np.random.default_rng(72)
    x=rng.normal(size=(6,64));Q,rank=tangent_basis(x,73,width=32)
    assert Q.shape==(64,32) and rank==6
    np.testing.assert_allclose(x@Q,0,atol=1e-9)
    R=rng.normal(size=(128,24))*np.linspace(.1,2.,24)
    D=rng.normal(size=(6,32,40))*np.linspace(.2,2.,32)[None,:,None]
    V=np.ones((6,32),dtype=bool)
    L,m=learn_lifts(Q,R,D,V,74)
    assert m['status']=='trained_transport_not_native_gain'
    for k,W in L.items():
        np.testing.assert_allclose(W@W.T,np.eye(24),atol=1e-10)
    np.testing.assert_allclose(L['sensitive'].T@L['sensitive'],L['same_subspace_sham'].T@L['same_subspace_sham'],atol=1e-10)
    assert m['objective']['sensitive']>=max(m['objective'].values())-1e-10
    gold=gram(R[:6]@L['random'])
    baseline=gram([combine(a,b)[0]for a,b in zip(x,R[:6]@L['random'])])
    for W in L.values():
        np.testing.assert_allclose(gram(R[:6]@W),gold,atol=1e-9)
        np.testing.assert_allclose(gram([combine(a,b)[0]for a,b in zip(x,R[:6]@W)]),baseline,atol=1e-9)

def test_calibration_refuses_eventless_or_rank_deficient_measurements():
    rng=np.random.default_rng(75);Q,_=tangent_basis(rng.normal(size=(6,64)),76,width=32)
    R=rng.normal(size=(128,24));D=np.zeros((6,32,40))
    L,m=learn_lifts(Q,R,D,np.zeros((6,32),dtype=bool),77)
    assert L is None and m['status']=='abstain_event_pairs'
    L,m=learn_lifts(Q,R,D,np.ones((6,32),dtype=bool),77)
    assert L is None and m['status']=='abstain_rank'

def test_cka_geometry_contract_and_no_constant_response_claim():
    rng=np.random.default_rng(78);x=rng.normal(size=(20,8));P=np.linalg.qr(rng.normal(size=(8,8)))[0]
    assert abs(cka(x,x@P)-1)<1e-12
    assert cka(x,np.ones((20,4))) is None
