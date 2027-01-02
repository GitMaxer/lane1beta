import numpy as np
import pytest
from .relative_orientation import RelativeBatch,RelativeMetric

def test_local_positive_frame_preference_and_version():
    rng=np.random.default_rng(5151);a=rng.normal(size=(500,8));b=rng.normal(size=(500,8));c=np.arange(500)%2
    axis=np.eye(8)[c];switch=np.sum((a*axis)**2,axis=1)>np.sum((b*axis)**2,axis=1)
    near=np.where(switch[:,None],b,a);far=np.where(switch[:,None],a,b)
    x=RelativeBatch(near,far,c,tuple(f'group{i//10}'for i in range(len(a))),'fit')
    fixed=RelativeMetric.fit(x,2,'euclid');model=RelativeMetric.fit(x,2,'relative')
    assert np.mean(model.margin(x)>0)>np.mean(fixed.margin(x)>0)+.10
    assert (model.weights>0).all() and not model.frame.flags.writeable and not model.execution_permitted
    with pytest.raises(ValueError):model.margin(RelativeBatch(near,far,c,x.groups,'other'))
    with pytest.raises(ValueError):RelativeMetric.fit(RelativeBatch(near,far,c,('one',)*len(a),'fit'),2,'relative')
