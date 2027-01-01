import json,pytest
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_owner import NestedTypedOwner
from experiments.knowledge_core_unification.orange_spatial_atlas.continuous_atlas_owner import ContinuousAtlasOwner
from experiments.knowledge_core_unification.orange_spatial_atlas.learned_phase_chart import LearnedPhaseChart,PhaseObservation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_source_chart import SphericalSourceChart,DirectionObservation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_atlas import SphericalBand
from experiments.knowledge_core_unification.orange_spatial_atlas.spatial_geometry_bridge import SpatialPacket,SpatialGeometryBridge
def check(b,l,kind):
    p=b.issue(l);assert p.kind==kind and SpatialPacket.parse(p.wire())==p
    q=dict(version='hkb.query.v1',scope=p.scope,context=p.context,time=0,provenance=p.source_pin,cue64=[.1]*64,micro={},uncertain=False,orientations=[dict(predicate='r',from_role='a',identity=p.identity,to_role='b',confidence=.9)])
    raw=json.dumps(q).encode();r=b.inspect_hkb(l,p,raw,expected_query_sha=sha256(raw).hexdigest())
    assert r.status=='separate_geometry_only'and not r.execution_permitted
    for consumer in ('zap','post_ca3'):
        r=b.inspect_receiver(l,p,consumer=consumer,schema='atlas.spatial.v1',source_pin=p.source_pin,chart_pin=p.chart_pin,width=p.width,kind=p.kind,adapter_pin='d'*64)
        assert not r.authority and not r.execution_permitted
    return p
def test_three_geometry_types_and_current_source():
    t=NestedTypedOwner();l=t.register(TypedWitness('src','node',0,'a'*64,((1,(2,)),)),3);b=SpatialGeometryBridge(t,context='ctx')
    check(b,l,'typed_role_bundle')
    c=ContinuousAtlasOwner()
    phase=LearnedPhaseChart.from_model('a'*64,'b'*64,'fixture',1,dict(support=[(i%19,)for i in range(32)],frequency_values=[[.7]]*32,weights=[1/32]*32,mu=[0.]*19,sd=[1.]*19))
    a=PhaseObservation.from_values('phase',0,'a'*64,np.arange(19,dtype=float));l=c.register('src',phase,a);b=SpatialGeometryBridge(c,context='ctx');p=check(b,l,'learned_phase_point')
    n=PhaseObservation.from_values('phase',1,'a'*64,np.arange(19,dtype=float)+1);m=c.revise(l,n)
    with pytest.raises(ValueError):b.verify(m,p)
    with pytest.raises(ValueError):c.extend(m)
    chart=SphericalSourceChart('a'*64,'b'*64,(SphericalBand(0,7,(1/8,)*8),SphericalBand(8,15,(1/8,)*8),SphericalBand(16,21,(1/6,)*6,28)),((1.,),(.8,.2),(.4,.1,.5)))
    o=DirectionObservation('sphere',0,'a'*64,(('a',(1.,0.,0.),1.),('b',(0.,1.,0.),.8)))
    l=c.register('src',chart,o);p=check(b,l,'spherical_mixture');m=c.extend(l);x=check(b,m,'spherical_mixture');assert p.payload==x.payload[:256]
    q=c.rotate_candidate(m,Rotation.from_rotvec([.2,.3,.4]))
    with pytest.raises(ValueError):b.verify(m,q)
    with pytest.raises(ValueError):b.verify(m,p)
    n=DirectionObservation('sphere',1,'a'*64,(('a',(1.,0.,0.),1.),));z=c.revise(m,n,atom_id='b');check(b,z,'spherical_mixture')
    with pytest.raises(ValueError):c.read(m)
    c.retire(z)
    with pytest.raises(ValueError):c.read(z)
