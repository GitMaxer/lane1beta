import numpy as np
from scipy.optimize import check_grad
from .query_conditioned_metric import paired_inventory
from .partition_local_metric import partition,partition_objective,fit_partition_metric
from .contrastive_orientation import ContrastiveOrientation

def test_partition_gradient_and_per_query_exact_score_reduction():
    rng=np.random.default_rng(27801);x=rng.normal(size=(12,3));y=rng.normal(size=(12,3));g=np.repeat(np.arange(4),3)
    fields=paired_inventory(x,y,g);gates=partition(x);center=np.ones(12);theta=center+.2*rng.normal(size=12)
    assert np.allclose(gates.sum(axis=1),1)and(gates>0).all()
    fn=lambda t:partition_objective(t,*fields,center,.01,gates)[0]
    grad=lambda t:partition_objective(t,*fields,center,.01,gates)[1]
    assert check_grad(fn,grad,theta)<1e-6
    m=fit_partition_metric(x,y,g,source_view='a',target_view='b');p=m.penalty(x)
    assert (p>=0).all() and m.model_bytes==96 and not m.execution_permitted
    actual=m.score(x,y,source_view='a',target_view='b')
    for i in range(len(x)):
        ref=ContrastiveOrientation('cross_diagonal','a','b',3,tuple((*m.coefficients[:3],*p[i])),.01,1,True)
        assert np.allclose(actual[i],ref.score(x[i:i+1],y,source_view='a',target_view='b')[0],atol=1e-12,rtol=1e-12)
    frozen=m.penalty(x,context=np.zeros_like(x))
    assert np.allclose(frozen,frozen[:1])
