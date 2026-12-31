"""Source-local PPMI numerical primitives, no dataset or benchmark import."""
import numpy as np
from scipy import sparse

def prior(m,exponent=.75):
    marg=np.asarray(m.sum(0),dtype=np.float64).ravel()
    # Full pinned vocabulary, smoothing for absent reference contexts.
    p=(marg+1.)**exponent;return p/p.sum()

def local_ppmi(m,p,shift=0.):
    if not sparse.isspmatrix_csr(m) or np.any(m.data<0) or p.shape!=(m.shape[1],) or np.any(p<=0):raise ValueError('nonnegative sparse row counts and pinned positive prior')
    q=m.tocoo();r=np.asarray(m.sum(1),dtype=np.float64).ravel()
    z=np.maximum(np.log(q.data.astype(np.float64)/(r[q.row]*p[q.col]))-shift,0.)
    out=sparse.csr_matrix((z,(q.row,q.col)),shape=m.shape);out.eliminate_zeros();return out
