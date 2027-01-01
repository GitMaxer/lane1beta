import numpy as np
import pytest
from .somatic_sensitivity_bridge import design,fit_somatic_receiver

def test_local_path_jacobian_matches_explicit_branch_sum():
    rng=np.random.default_rng(451)
    x=rng.normal(size=(5,12));j=rng.normal(size=(5,7,3));mask=np.arange(12)%3
    w=rng.normal(size=12);W=np.zeros((3,12));W[mask,np.arange(12)]=w
    explicit=np.einsum('tnk,tk->tn',j,x@W.T)
    assert np.allclose(design(x,j,mask)@w,explicit.ravel())

def test_held_geometry_and_equal_norm_with_independent_jacobian():
    rng=np.random.default_rng(4512);Z,K,D,N=2,3,12,8
    masks=np.tile(np.arange(D)%K,(Z,1));prior=np.zeros((Z,K,D));truth=np.zeros_like(prior)
    for z in range(Z):
        prior[z,masks[z],np.arange(D)]=rng.normal(size=D)
        truth[z,masks[z],np.arange(D)]=rng.normal(size=D)
        truth[z]*=np.linalg.norm(prior[z])/np.linalg.norm(truth[z])
    def rows(n):
        X=rng.normal(size=(n,Z,D));J=rng.normal(size=(n,Z,N,K))
        return X,J,np.einsum('tznk,tzk->tzn',J,np.einsum('tzd,zkd->tzk',X,truth))
    fit=rows(32);cal=rows(20);held=rows(16)
    W,r=fit_somatic_receiver(*fit,*cal,prior,masks)
    assert r['selected_lambda'] is not None and r['selected_cal']<r['analytic_cal']*1e-4
    x,j,y=held
    def loss(w):return np.mean((np.einsum('tznk,tzk->tzn',j,np.einsum('tzd,zkd->tzk',x,w))-y)**2)
    assert loss(W)<loss(prior)*1e-4
    assert np.allclose(np.linalg.norm(W,axis=(1,2)),np.linalg.norm(prior,axis=(1,2)))
    with pytest.raises(ValueError):fit_somatic_receiver(*fit,*cal,prior,masks.astype(float))
    bad=list(fit);bad[1]=bad[1].copy();bad[1][0,0,0,0]=np.nan
    with pytest.raises(ValueError):fit_somatic_receiver(*bad,*cal,prior,masks)
