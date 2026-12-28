import numpy as np
import pytest
from tools.probes.cam_sparse_maxmin_verifier import verify

def sample(v=3):
    W=np.zeros((4,v),np.float32)
    X=np.eye(4,dtype=np.float32)[:2].copy()
    T=np.eye(4,dtype=np.float32)[2:3].copy()
    Y=np.array([0,1],np.int64)
    pos=np.array([0,1],np.int64)
    rival=np.array([1,0],np.int64)
    weight=np.array([.5,.5],np.float64)
    return W,X,Y,T,pos,rival,weight

def test_full_50257_rivals_and_last_column_counterexample():
    W,X,Y,T,p,r,l=sample(50257)
    c=W.copy();c[0,0]=.5;c[1,1]=.5
    a=verify(W,X,Y,T,p,r,l,radius=1.,margin=.2,terminal_epsilon=1e-5,candidate=c,block=127)
    assert a["status"]=="numerical_feasible_witness"
    assert a["execution_permitted"] is False
    assert a["candidate"]["checked_rivals"]==2*50256
    assert a["candidate"]["observed_min_margin"]==.5
    c[0,-1]=.75
    b=verify(W,X,Y,T,p,r,l,radius=1.,margin=.2,terminal_epsilon=1e-5,candidate=c,block=512)
    assert b["status"]=="unresolved"
    assert b["candidate"]["row_worst_rivals"][0]==50256
    assert b["candidate"]["observed_min_margin"]==-.25

def test_sparse_dual_conflicting_rows_and_zero_terminal():
    W,X,Y,T,p,r,l=sample()
    X[1]=X[0]
    a=verify(W,X,Y,T,p,r,l,radius=2.,margin=.15)
    assert a["status"]=="conditional_numerical_infeasible"
    assert 0<a["dual_upper"]<.15
    # Terminal multiplier exactly cancels direction, no rank truncation;
    # epsilon budget enters upper bound independently.
    W,X,Y,T,p,r,l=sample()
    T=X[:1].copy()
    p=p[:1];r=r[:1];l=np.array([1.],np.float64)
    coeff=np.array([[1.,-1.]],np.float64)
    a=verify(W,X,Y,T,p,r,l,radius=2.,margin=.15,terminal_coefficients=coeff)
    b=verify(W,X,Y,T,p,r,l,radius=2.,margin=.15,terminal_epsilon=.1,terminal_coefficients=coeff)
    assert a["status"]=="conditional_numerical_infeasible"
    assert b["status"]=="unresolved" and b["dual_raw_upper"]==.2

@pytest.mark.parametrize("kind",["wrong_target","bad_weight","duplicate","negative","nan_unseen","bad_multiplier","bad_candidate","oversize_block"])
def test_negative_controls(kind):
    W,X,Y,T,p,r,l=sample()
    kw=dict(radius=1.,margin=.2)
    if kind=="wrong_target":r[0]=Y[0]
    elif kind=="bad_weight":l[0]=.1
    elif kind=="duplicate":p[1]=p[0];r[1]=r[0]
    elif kind=="negative":l[0]=-.5
    elif kind=="nan_unseen":W[-1,-1]=np.nan
    elif kind=="bad_multiplier":kw["terminal_coefficients"]=np.zeros((2,2),np.float64)
    elif kind=="bad_candidate":kw["candidate"]=W.astype(np.float64)
    elif kind=="oversize_block":kw["block"]=513
    with pytest.raises(ValueError):verify(W,X,Y,T,p,r,l,**kw)

def test_dense_reference_covers_all_rows_and_no_input_mutation():
    rng=np.random.default_rng(42)
    W=rng.normal(size=(6,17)).astype(np.float32)
    X=rng.normal(size=(4,6)).astype(np.float32)
    T=rng.normal(size=(3,6)).astype(np.float32)
    Y=np.array([0,3,7,11],np.int64)
    p=np.arange(4,dtype=np.int64);r=np.array([2,4,8,12],np.int64);l=np.full(4,.25,np.float64)
    c=(W+.01*rng.normal(size=W.shape)).astype(np.float32)
    before=[a.tobytes() for a in (W,X,Y,T,p,r,l,c)]
    B=rng.normal(size=(len(T),len(np.unique(np.r_[Y[p],r])))).astype(np.float64)
    a=verify(W,X,Y,T,p,r,l,radius=1.,margin=.2,terminal_epsilon=.1,terminal_coefficients=B,candidate=c,block=3)
    z=X.astype(np.float64)@c.astype(np.float64)
    margins=z[np.arange(4),Y,None]-z
    margins[np.arange(4),Y]=np.inf
    np.testing.assert_allclose(a["candidate"]["row_min_margins"],margins.min(1),rtol=0,atol=1e-12)
    assert a["candidate"]["outward_lower"]<=margins.min()
    d=c.astype(np.float64)-W.astype(np.float64)
    assert a["candidate"]["rounded_delta_norm_upper"]>=np.linalg.norm(d)
    assert a["candidate"]["terminal_drift_upper"]>=np.abs(T.astype(np.float64)@d).max()
    # Independent dense (small only) support and multiplier oracle.
    x=X.astype(np.float64); w=W.astype(np.float64); terminal=T.astype(np.float64)
    g=np.zeros_like(w); baseline=0.
    for i,j,weight in zip(p,r,l,strict=True):
        g[:,Y[i]]+=weight*x[i];g[:,j]-=weight*x[i]
        baseline+=weight*(x[i]@(w[:,Y[i]]-w[:,j]))
    dense_b=np.zeros((len(T),W.shape[1]),np.float64)
    dense_b[:,np.unique(np.r_[Y[p],r])]=B
    ref=baseline+np.linalg.norm(g-terminal.T@dense_b)+.1*np.abs(dense_b).sum()
    assert abs(a["dual_raw_upper"]-ref)<1e-12
    assert a["dual_upper"]>=ref
    assert [a.tobytes() for a in (W,X,Y,T,p,r,l,c)]==before
