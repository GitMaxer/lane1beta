import numpy as np
import pytest
from .calibrated_branch_bridge import ridge_bridge

def test_independent_calibration_mask_norm_and_veto():
    rng=np.random.default_rng(42);mask=np.array([[0,0,1,1,1,0]]);p=np.array([[[1.,0,0,0,0,0],[0,0,1,0,0,0]]]);w=np.array([[[0.,1,0,0,0,0],[0,0,0,1,0,0]]]);X=rng.normal(size=(64,1,6));C=rng.normal(size=(32,1,6));Y=np.einsum('nzd,zkd->nzk',X,w);Yc=np.einsum('nzd,zkd->nzk',C,w)
    out,r=ridge_bridge(X,Y,C,Yc,p,mask);assert r['selected_cal']<r['analytic_cal'] and r['selected_lambda'] is not None;assert np.all(out[(np.arange(2)[None,:,None]!=mask[:,None,:])]==0);np.testing.assert_allclose(np.linalg.norm(out,axis=(1,2)),np.linalg.norm(p,axis=(1,2)))
    out,r=ridge_bridge(X,Y,C,np.einsum('nzd,zkd->nzk',C,p),p,mask);assert r['selected_lambda'] is None;np.testing.assert_array_equal(out,p)
