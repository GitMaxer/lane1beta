import numpy as np,pytest
from dataclasses import replace
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness,NestedTypedGeometry,create,verify,revise,extend,phases
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_lazy_typed_atlas import phases as oldphases

def W(epoch,obs,identity='node'):
    return TypedWitness('OEWN',identity,epoch,'a'*64,tuple((r,tuple(t))for r,t in sorted(obs.items())))
def test_new_role_extension_frozen_prefix_and_wire():
    a=W(0,{1:[2,3],4:[5]});c=create(a,19)
    b=W(1,{1:[2,3],4:[5],8:[7,9]});x=extend(c,a,b);y=extend(x,b)
    assert c.payload==x.prefix(64) and x.payload==y.prefix(256)
    assert verify(NestedTypedGeometry.parse(y.wire()),b)
    with pytest.raises(ValueError):verify(y,a)
    with pytest.raises(ValueError):extend(y,b)
    with pytest.raises(ValueError):c.role_geometry(8)
    assert len(x.role_geometry(8))==1 and len(y.role_geometry(8))==2
    assert phases(19,[2,7],9,31).tobytes()==oldphases(19,[2,7],9,31).tobytes()
def test_local_revocation_tombstone_and_repair():
    a=W(0,{1:[2,3],4:[5]});c=extend(extend(create(a,19),a),a)
    b=W(1,{4:[5]});x=revise(c,a,b,1)
    assert c.role_geometry(4)==x.role_geometry(4)
    assert all(not np.frombuffer(z,dtype='<c8').any()for z in x.role_geometry(1))
    u=W(2,{1:[2,3],4:[5]});y=revise(x,b,u,1);assert c.payload==y.payload
    with pytest.raises(ValueError):verify(c,b)
    with pytest.raises(ValueError):revise(c,a,W(1,{1:[2],4:[9]}),1)
    with pytest.raises(ValueError):revise(c,a,W(1,{1:[2,3],4:[5],9:[3]}),9)
    with pytest.raises(ValueError):extend(x,b,W(2,{1:[2],4:[5]})) # tombstone revival only revision
def test_tampering_foreign_and_noncanonical_refused():
    a=W(0,{1:[2],4:[5]});c=create(a,8)
    v=c.values.copy();v[0]+=1
    bad=replace(c,payload=v.tobytes())
    assert NestedTypedGeometry.parse(bad.wire())==bad # wire is not source authority
    with pytest.raises(ValueError):verify(bad,a)
    with pytest.raises(ValueError):verify(c,W(0,{1:[2],4:[5]},'other'))
    with pytest.raises(ValueError):NestedTypedGeometry.parse(c.wire()+b'\0')
    with pytest.raises(ValueError):replace(c,authority=True)
