import numpy as np
from .native_operator_metric import metric_lifts
from .native_operator_transport import tangent_basis,gram

def test_balanced_metric_and_matched_inverse_sham():
    rng=np.random.default_rng(90)
    Q,_=tangent_basis(rng.normal(size=(6,64)),91,width=32)
    R=rng.normal(size=(120,24))*np.linspace(.1,2.,24)
    D=rng.normal(size=(6,32,40))*np.linspace(.2,2.,32)[None,:,None]
    V=np.ones((6,32),dtype=bool)
    L,m=metric_lifts(Q,R,D,V,92)
    assert m['status']=='trained_metric_candidate_only'
    assert m['balanced_window_cv']<=m['top_cv']+1e-10
    assert m['balanced_window_mean']>=.6*m['top_mean']
    np.testing.assert_allclose(L['balanced']@L['balanced'].T,np.eye(24),atol=1e-10)
    np.testing.assert_allclose(gram(R@L['inverse']),gram(R@L['inverse_sham']),atol=1e-9)
    assert m['metric']['inverse']['condition']<=4.000001
    assert m['metric']['inverse']['source_isometry_error']>1e-4
    np.testing.assert_allclose((R@L['inverse'])@np.linalg.pinv(L['inverse']),R,atol=1e-9)
