from dataclasses import replace
import numpy as np,pytest
from scipy.spatial.transform import Rotation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_atlas import SphericalBand
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_source_chart import SphericalSourceChart,DirectionObservation
def chart():
    return SphericalSourceChart('a'*64,'b'*64,(SphericalBand(0,7,(1/8,)*8),SphericalBand(8,15,(1/8,)*8),SphericalBand(16,21,(1/6,)*6,28)),((1.,),(.8,.2),(.4,.1,.5)))
def test_source_chart_prefix_metric_rotation_and_candidate_refusal():
    c=chart();assert SphericalSourceChart.parse(c.wire())==c
    o=DirectionObservation('mixture',0,'a'*64,(('a',(1.,0.,0.),1.),('b',(0.,1.,0.),.8)))
    a=c.encode(o,64);b=c.encode(o,256);v=c.encode(o,512)
    assert a.payload==b.payload[:256]and b.payload==v.payload[:1024]and c.verify(v,o)
    R=Rotation.from_rotvec([.2,.3,-.4]);q=c.rotate(v,o,R)
    expected=c.encode(DirectionObservation('numerical-only',0,'a'*64,tuple((i,tuple(map(float,R.apply(x))),w)for i,x,w in o.atoms)),512)
    assert np.max(abs(q.values-expected.values))<2e-7
    with pytest.raises(ValueError):c.verify(q,o)
    with pytest.raises(ValueError):c.rotate(v,replace(o,epoch=1),R)
    n=DirectionObservation('mixture',1,'a'*64,(('a',(1.,0.,0.),1.),))
    z=c.revise(v,o,n,'b');assert c.verify(z,n)
    with pytest.raises(ValueError):c.verify(v,n)
    r=c.revise(z,n,replace(o,epoch=2),'b');assert r.payload==v.payload
    with pytest.raises(ValueError):SphericalSourceChart.parse(c.wire()+b'\0')
