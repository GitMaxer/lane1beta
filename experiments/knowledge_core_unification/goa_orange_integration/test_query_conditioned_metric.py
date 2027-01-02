import numpy as np
import pytest
from scipy.optimize import check_grad
from .query_conditioned_metric import paired_inventory,center_for,conditioned_objective,fit_query_conditioned

def test_conditional_and_affine_equal_parameter_gradient():
    rng=np.random.default_rng(27701);x=rng.normal(size=(12,3));y=rng.normal(size=(12,3));g=np.repeat(np.arange(4),3)
    fields=paired_inventory(x,y,g)
    for mode in ('conditional','full_affine'):
        center=center_for(3,mode);theta=center+.2*rng.normal(size=len(center))
        f=lambda t:conditioned_objective(t,*fields,center,.01,mode)[0]
        grad=lambda t:conditioned_objective(t,*fields,center,.01,mode)[1]
        assert len(theta)==12 and check_grad(f,grad,theta)<1e-6
        m=fit_query_conditioned(x,y,g,mode=mode,source_view='a',target_view='b')
        assert m.model_bytes==96 and np.isfinite(m.score(x,y,source_view='a',target_view='b')).all() and not m.execution_permitted
        if mode=='conditional':
            p=m.penalty(x);assert (p>0).all()
            assert np.allclose(m.score(x,y,source_view='a',target_view='b'),(p@(y*y).T-2*(x*np.asarray(m.coefficients[:3]))@y.T)/3)
            assert np.allclose(m.penalty(x,context=np.zeros_like(x)),m.penalty(x,context=np.zeros_like(x))[:1])
            with pytest.raises(ValueError):m.score(x,y,source_view='b',target_view='a')
            with pytest.raises(ValueError):m.penalty(x,context=x[:-1])
