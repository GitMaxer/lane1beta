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

def test_fixed_frame_metric_algebra_shares_and_invalid_context():
    rng=np.random.default_rng(5157);a=rng.normal(size=(30,6));b=rng.normal(size=(30,6));c=np.arange(30)%2
    x=RelativeBatch(a,b,c,tuple(f'group{i//3}'for i in range(len(a))),'fit')
    for method in ('euclid','diagonal','relative'):
        m=RelativeMetric.fit(x,2,method)
        s=np.eye(2)[c];zero=np.zeros_like(a);da=m.squared_distance(a,zero,s,source_version='fit');db=m.squared_distance(b,zero,s,source_version='fit')
        np.testing.assert_allclose(m.margin(x),(db-da)/np.sum(a*a+b*b,1),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(m.squared_distance(a,b,s,source_version='fit'),m.squared_distance(b,a,s,source_version='fit'),rtol=0,atol=0)
        mix=np.tile([.3,.7],(len(a),1))
        expected=.3*m.squared_distance(a,b,np.tile([1.,0.],(len(a),1)),source_version='fit')+.7*m.squared_distance(a,b,np.tile([0.,1.],(len(a),1)),source_version='fit')
        np.testing.assert_allclose(m.squared_distance(a,b,mix,source_version='fit'),expected,rtol=2e-15,atol=2e-15)
        assert np.all(expected>0)
        with pytest.raises(ValueError):m.squared_distance(a,b,mix*2,source_version='fit')
    with pytest.raises(ValueError):RelativeBatch(a,b,c+.3,x.groups,'fit')
