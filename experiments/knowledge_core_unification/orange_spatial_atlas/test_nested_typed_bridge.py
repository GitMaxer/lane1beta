from dataclasses import replace
from hashlib import sha256
import json,pytest
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_owner import NestedTypedOwner
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_bridge import TypedAtlasBridge

def witness(epoch,obs):
    return TypedWitness('OEWN','synset',epoch,'a'*64,tuple((r,tuple(v))for r,v in sorted(obs.items())))
def hkb(view,identity='synset',uncertain=False,provenance=None):
    # Independent API fixture, not a learned HMCE/native cue.
    o=dict(version='hkb.query.v1',scope=view.scope,context=view.context,time=0,
        provenance=view.source_pin if provenance is None else provenance,cue64=[.125]*64,micro={},uncertain=uncertain,
        orientations=[dict(predicate='relation',from_role='source',identity=identity,to_role='target',confidence=.8)])
    return json.dumps(o,sort_keys=True,separators=(',',':')).encode()
def test_bridge_exact_sidecar_hkb_reference_and_receiver_metadata():
    o=NestedTypedOwner();l=o.register(witness(0,{1:[2,3],4:[5]}),12)
    b=TypedAtlasBridge(o,context='typed')
    p=b.issue(l);v=b.verify(l,p);assert v.values.tobytes()==o.read(l).payload
    m=o.extend(l);x=b.issue(m);q=b.verify(m,x);assert v.values.tobytes()==q.values[:64].tobytes() and not v.prefix_matches(q)
    for consumer in ('zap','post_ca3'):
        r=b.inspect_receiver(m,x,consumer=consumer,schema='atlas.role_bundle.v1',source_pin=q.source_pin,chart_pin=q.chart_pin,width=q.width,adapter_pin='b'*64)
        assert not r.authority and not r.execution_permitted and r.status=='metadata_only'
    pkt=hkb(q);r=b.inspect_hkb(m,x,pkt,expected_query_sha=sha256(pkt).hexdigest());assert r.status=='separate_geometry_only' and not r.execution_permitted
    with pytest.raises(ValueError):b.verify(m,replace(x,atlas=p.atlas))
    with pytest.raises(ValueError):b.verify(m,p)
    with pytest.raises(ValueError):b.inspect_receiver(m,x,consumer='zap',schema='atlas.role_bundle.v1',source_pin=q.source_pin,chart_pin=q.chart_pin,width=64,adapter_pin='b'*64)
    for pkt in (hkb(q,identity='foreign'),hkb(q,uncertain=True),hkb(q,provenance='c'*64)):
        with pytest.raises(ValueError):b.inspect_hkb(m,x,pkt,expected_query_sha=sha256(pkt).hexdigest())
