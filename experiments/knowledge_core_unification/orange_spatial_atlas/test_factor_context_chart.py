import numpy as np
from scipy import sparse
from .factor_context_chart import ContextChart

def test_local_source_context_correction():
    rng=np.random.default_rng(42);X=sparse.csr_matrix(rng.poisson(1.5,size=(40,40)).astype(float))
    c=ContextChart.fit(X,np.arange(40),10,widths=(8,8,4),seed=7)
    a=c.encode(X);d=X.toarray();d[:10,:20]*=2;d[1,:20]=0;b=c.encode(sparse.csr_matrix(d))
    assert np.array_equal(a.values[:,8:16],b.values[:,8:16])
    assert np.array_equal(a.values[10:],b.values[10:])
    assert not b.observed[0][1]
    assert np.all(b.values[1,:8]==0)
