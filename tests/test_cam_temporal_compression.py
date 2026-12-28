import pytest
import torch
from ziwago.research.cam_temporal_compression import fit_factors,distortion,factor_output,temporal_projection_if_scoped


def fixtures():
    gen=torch.Generator().manual_seed(7)
    W=torch.randn(20,12,generator=gen)*.1
    Q,_=torch.linalg.qr(torch.randn(20,3,dtype=torch.float64,generator=gen))
    X=torch.randn(40,20,dtype=torch.float64,generator=gen)
    return W,Q,X

@pytest.mark.parametrize('method',['predictive','weight_svd','random'])
def test_factors_protect_old_frozen_projection(method):
    W,Q,X=fixtures()
    plan=fit_factors(W,Q,X,2,method=method,source_sha256='0'*64,anchor_sha256='1'*64)
    assert plan.packed_elements==5*(20+12)<plan.dense_elements
    assert float((Q.T@(plan.left.double()@plan.right.double()-W.double())).norm())<1e-5
    assert torch.allclose(factor_output(plan,Q.T.float()),Q.T.float()@W,atol=1e-6,rtol=0.)
    assert distortion(plan,W,X)['normalized_error']>=0

def test_predictive_subspace_minimizes_train_output_error_vs_fixed_weight_rank():
    W,Q,X=fixtures();kw=dict(source_sha256='0'*64,anchor_sha256='1'*64)
    a=fit_factors(W,Q,X,4,method='predictive',**kw);b=fit_factors(W,Q,X,4,method='weight_svd',**kw)
    assert distortion(a,W,X)['normalized_error']<=distortion(b,W,X)['normalized_error']+1e-6

def test_source_change_and_bad_rank_reject():
    W,Q,X=fixtures();kw=dict(source_sha256='0'*64,anchor_sha256='1'*64)
    a=fit_factors(W,Q,X,2,method='predictive',**kw)
    with pytest.raises(ValueError):distortion(a,W+1,X)
    with pytest.raises(ValueError):fit_factors(W,Q,X,13,method='predictive',**kw)

def test_default_hook_inert():
    assert temporal_projection_if_scoped(object(),None,'bins') is None
