import numpy as np
from scipy.optimize import check_grad
from .compact_phase_partition import paired_phase_inventory,center_for,phase_objective,gates,fit_compact_phase,encode_phase
def test_equal_parameter_matrix_free_gradient_and_local_score():
    r=np.random.default_rng(28001);D=8;K=4;x=r.normal(size=(12,D));y=r.normal(size=(12,D));g=np.repeat(np.arange(4),3);fields=paired_phase_inventory(x,y,g)
    for mode in ('partition','banded','diagonal'):
        center,_=center_for(D,K,mode);theta=center+.02*r.normal(size=len(center));cg=gates(x,K)if mode=='partition'else None
        sh=np.stack([np.roll(x,-o,axis=1)for o in (0,1,-1,2)])if mode=='banded'else None
        f=lambda t:phase_objective(t,*fields,center,.01,mode,K,cg,sh)[0]
        grad=lambda t:phase_objective(t,*fields,center,.01,mode,K,cg,sh)[1]
        assert check_grad(f,grad,theta)<1e-6
        m=fit_compact_phase(x,y,g,mode=mode,source_view='a',target_view='b')
        assert m.model_bytes==8*(D if mode=='diagonal'else(K+1)*D)and not m.execution_permitted
        score=m.score(x,y,source_view='a',target_view='b');assert np.isfinite(score).all()
        if mode=='partition':
            p=m.penalty(x);assert(p>=0).all()and np.allclose(score,(p@(y*y).T-2*(x*np.asarray(m.coefficients[:D]))@y.T)/D)
            assert np.allclose(gates(x).sum(axis=1),1)
def test_encoder_unit_phase_for_all_high_widths():
    r=np.random.default_rng(28003);x=r.normal(size=(5,12))
    for D in (64,256,512):
        A=r.normal(size=(D//2,12));z=encode_phase(x,A)
        assert z.shape==(5,D) and np.allclose((z.reshape(5,-1,2)**2).sum(-1),1.)
