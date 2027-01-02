import numpy as np
import pytest
from scipy.optimize import check_grad
from .contrastive_affine_euclidean import affine_dataset,affine_objective,fit_affine_euclidean

def test_affine_full_distance_and_training_objective_gradient():
    rng=np.random.default_rng(27601);x=rng.normal(size=(12,4));y=x*np.array([1.2,-.8,.7,1.1])+np.array([.5,-.4,.1,.2]);g=np.repeat(np.arange(4),3)
    F,offset,mask,t,w=affine_dataset(x,y,g);center=np.r_[np.ones(4),np.zeros(4)];theta=center+.2*rng.normal(size=8)
    fn=lambda q:affine_objective(q,F,offset,mask,t,w,center,.01)[0]
    grad=lambda q:affine_objective(q,F,offset,mask,t,w,center,.01)[1]
    assert check_grad(fn,grad,theta)<1e-6
    m=fit_affine_euclidean(x,y,g,source_view='phone',target_view='watch')
    pred=x*np.asarray(m.scale)+np.asarray(m.shift)
    v=m.score(x,y,source_view='phone',target_view='watch')
    assert np.array_equal(v,np.mean((pred[:,None,:]-y[None,:,:])**2,axis=-1)) and m.model_bytes==2*4*8 and not m.execution_permitted
    q=np.r_[m.scale,m.shift]
    for group in range(4):
        ids=np.flatnonzero(g==group);linear=F[ids,:3]@q+offset[ids,:3]
        assert np.allclose(v[np.ix_(ids,ids)]-linear,np.mean(pred[ids]**2,axis=1)[:,None])
    with pytest.raises(ValueError):m.score(x,y,source_view='watch',target_view='phone')

def test_source_group_and_ridge_boundaries():
    x=np.arange(12.).reshape(6,2);y=x*.5+1.;g=np.repeat(np.arange(3),2)
    m=fit_affine_euclidean(x,y,g,source_view='a',target_view='b',method='ridge')
    assert m.model_bytes==32 and m.converged
    with pytest.raises(ValueError):fit_affine_euclidean(x,y,np.zeros(6),source_view='a',target_view='b')
