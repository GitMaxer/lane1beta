import numpy as np
import unittest
from experiment import intervals,unit,orth,panel

def test_valid_bounds_matched(cond):
    for eps in [0,.005,.03]:
        for local in [False,True]:
            r=panel(981,32,cond,eps,32,64,local)
            for m in ['spectral','rowwise','hybrid']:
                assert r['results'][m]['bound_viol']==0
                assert r['results'][m]['wrong']==0

def test_full_rank_exact_transport():
    rng=np.random.default_rng(42)
    d=16
    X=unit(rng.normal(size=(d,d)))
    R=orth(rng,d)
    q=unit(rng.normal(size=(32,d)))
    c=unit(rng.normal(size=(64,d)))
    lo,hi=intervals(X,X@R,q,c,0,'hybrid')
    t=q@R@c.T
    assert np.max(abs(lo-t))<1e-10
    assert np.max(abs(hi-t))<1e-10

def test_singular_refuses():
    X=np.ones((3,4))
    with unittest.TestCase().assertRaises(ValueError):intervals(X,X,unit(X),unit(X),0,'hybrid')

def test_naive_false_certificate_exists():
    r=panel(201,16,128,0,128,256,True)
    assert r['results']['naive']['wrong']>0
    assert r['results']['hybrid']['wrong']==0

if __name__=='__main__':
    for c in [1,4,16,128]: test_valid_bounds_matched(c)
    test_full_rank_exact_transport(); test_singular_refuses(); test_naive_false_certificate_exists()
    print('7/7 checks passed')
