import numpy as np
import pytest
from .contrastive_orientation import features,dataset,objective,reference,fit_contrastive

def test_exact_gradient_and_identity_discriminative_geometry():
    rng=np.random.default_rng(27101);x=rng.normal(size=(8,3));y=rng.normal(size=(8,3));g=np.repeat([0,1],4)
    for mode in ('raw_diagonal','cross_diagonal','cross_full','phase_diagonal'):
        xx=np.exp(1j*x)if mode=='phase_diagonal'else x;yy=np.exp(1j*y)if mode=='phase_diagonal'else y
        F,m,t,w=dataset(xx,yy,g,mode);center,_=reference(3,mode);theta=center+rng.normal(scale=.02,size=len(center))
        f,grad=objective(theta,F,m,t,w,center,.1)
        for i in range(len(theta)):
            delta=np.zeros(len(theta));delta[i]=1e-6
            numerical=(objective(theta+delta,F,m,t,w,center,.1)[0]-objective(theta-delta,F,m,t,w,center,.1)[0])/2e-6
            assert abs(numerical-grad[i])<1e-7
        if mode.startswith('cross'):
            M=features(xx,yy,mode)@center;raw=features(xx,yy,'raw_diagonal')@np.ones(3)
            assert np.allclose(M+np.mean(xx**2,axis=1)[:,None],raw)
def test_positive_metric_and_directed_view_guard():
    rng=np.random.default_rng(27103);x=rng.normal(size=(20,4));y=x.copy();y[:,1:]=rng.normal(size=(20,3));g=np.repeat(range(4),5)
    m=fit_contrastive(x,y,g,mode='raw_diagonal',source_view='a',target_view='b')
    assert all(v>=0 for v in m.coefficients)and m.metric and not m.execution_permitted
    assert m.coefficients[0]>min(m.coefficients[1:])
    assert m.score(x,y,source_view='a',target_view='b').shape==(20,20)
    with pytest.raises(ValueError):m.score(x,y,source_view='b',target_view='a')
