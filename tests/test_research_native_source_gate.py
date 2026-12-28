import pytest
from ziwago.research.native_source_gate import parse_source_key,SourceGate
def test_actual_positive_only_and_conflicting_rare():
    assert parse_source_key({"key":"1:2:3:-1:9","target_ids":[9]})==(1,2,3)
    with pytest.raises(ValueError):parse_source_key({"key":"1:-1:9","target_ids":[8]})
    row={"sources":{"10":[1,2,3],"20":[1,4,5]},"source_query":[1,2,3],"comparisons":[dict(dht_episode_id=10,status="positive",current_owner=True,prefix_mismatch_count=0,strength=.5)]}
    p=SourceGate(1.,1.,2,0.)
    assert p.select(row)==10
    row["source_query"]=[1,2,3,4];assert p.select(row) is None
    row["source_query"]=[1,4,5];assert p.select(row) is None # not a native candidate
    row["source_query"]=[1,2,3];row["comparisons"][0]["current_owner"]=False;assert p.select(row) is None
