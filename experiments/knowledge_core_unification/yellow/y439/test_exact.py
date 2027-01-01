from itertools import product
import numpy as np
from .exact import allocate

def oracle(x,q,radius):
    ex=22;u=np.rint(q.astype('f8')*2**ex).astype(int);idx=np.flatnonzero(u);best=None
    for offs in product(range(-radius,radius+1),repeat=len(idx)):
        if sum(offs):continue
        v=u.copy();v[idx]+=offs
        if np.any(v[idx]<=0):continue
        d=(v.astype('f4')/2**ex).astype('f4')
        if np.array_equal((x+d)-x,d):
            val=(sum(k*k for k in offs),offs)
            if best is None or val<best:best=val
    return best

def test_exact_oracle_200():
    rng=np.random.default_rng(42)
    for _ in range(200):
        x=rng.uniform(-.05,.05,3).astype('f4');q=(rng.integers(1,2**19,3).astype('f4')/2**22).astype('f4')
        d,r=allocate(x,q,radius=2);b=oracle(x,q,2)
        assert (r['status']=='exact')==(b is not None)
        if b is not None:assert r['squared']==b[0] and np.array_equal((x+d)-x,d) and float(d.astype('f8').sum())==float(q.astype('f8').sum())

def test_nonrepresentable_single():
    x=np.array([.008319106884300709],dtype='f4');q=np.array([.058476924896240234],dtype='f4');d,r=allocate(x,q);assert r['status']=='unmatched' and np.array_equal(q,d)
