import json,pytest
from hashlib import sha256
from experiments.knowledge_core_unification.orange_spatial_atlas.learned_phase_chart import LearnedPhaseChart
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_owner import NestedTypedOwner
from experiments.knowledge_core_unification.orange_spatial_atlas.spatial_geometry_bridge import SpatialGeometryBridge
from experiments.knowledge_core_unification.hkb.contract import Query


def base_model():
    return dict(support=[(i%19,)for i in range(32)],frequency_values=[[.7]for _ in range(32)],
                weights=[1/32]*32,mu=[0.]*19,sd=[1.]*19)


@pytest.mark.parametrize('bad',('extra_support','extra_frequency','missing_frequency','extra_axis'))
def test_model_never_truncates_mismatched_frequency_association(bad):
    model=base_model()
    if bad=='extra_support':model['support'].append((0,))
    elif bad=='extra_frequency':model['frequency_values'].append([.9])
    elif bad=='missing_frequency':model['support'][0]=(0,1)
    else:model['frequency_values'][0]=[.7,.8]
    with pytest.raises(ValueError,match='support/frequency alignment'):
        LearnedPhaseChart.from_model('a'*64,'b'*64,'test',1,model)


def test_current_hkb_reference_refuses_revision_during_query_parse(monkeypatch):
    owner=NestedTypedOwner()
    lease=owner.register(TypedWitness('src','node',0,'a'*64,((1,(2,)),)),3)
    bridge=SpatialGeometryBridge(owner,context='ctx')
    p=bridge.issue(lease)
    q=dict(version='hkb.query.v1',scope=p.scope,context=p.context,time=0,provenance=p.source_pin,
           cue64=[.1]*64,micro={},uncertain=False,orientations=[dict(predicate='r',from_role='a',identity=p.identity,to_role='b',confidence=.9)])
    raw=json.dumps(q).encode();orig=Query.parse
    def parse_and_retire(packet):
        value=orig(packet);owner.retire(lease);return value
    monkeypatch.setattr(Query,'parse',staticmethod(parse_and_retire))
    with pytest.raises(ValueError,match='stale or foreign chart lease'):
        bridge.inspect_hkb(lease,p,raw,expected_query_sha=sha256(raw).hexdigest())
