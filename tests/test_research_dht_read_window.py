import pytest
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.vector_dht_scan import compile_dht
from ziwago.research.dht_read_window import prepare,current

def fixture():
    d=SBCVSAShardedHippocampus(shard_capacity=10);q=[(1,)*16]*4
    for _ in range(10):d.store_composite_episode(q)
    return d,q

def test_conservative_identity_guard():
    d,q=fixture();s=compile_dht(d);r=prepare(d,s);assert current(d,r)
    d.episode_slot_codes[0]=tuple(list(d.episode_slot_codes[0]))
    assert not current(d,r)
    r=prepare(d,s);assert current(d,r)
    d.store_composite_episode(q);assert not current(d,r)
    with pytest.raises(ValueError):prepare(d,s)

def test_membership_missing_or_role_replaced():
    d,q=fixture();r=prepare(d,compile_dht(d));d.shard_buckets[1].clear()
    assert not current(d,r)
    d,q=fixture();r=prepare(d,compile_dht(d));d.role_codes[0]=tuple(list(d.role_codes[0]))
    assert not current(d,r)

def test_same_value_rebuilt_owner_refused():
    d,q=fixture();r=prepare(d,compile_dht(d));other,_=fixture()
    assert not current(other,r)
