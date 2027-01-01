import numpy as np
from .context_stability_metric import fit_metric

def test_local_metric_independent_and_missing():
    rng=np.random.default_rng(42);x=rng.normal(size=(128,64));y=x+rng.normal(size=x.shape)*.4
    m=fit_metric(x,y);a=m.apply(x);z=x.copy();z[:,:24]*=1.5;b=m.apply(z)
    assert np.array_equal(a[:,24:],b[:,24:])
    z[:2,:24]=0;c=m.apply(z);assert np.all(c[:2,:24]==0)
