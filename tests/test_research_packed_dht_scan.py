import random
import pytest
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.packed_dht_scan import pack,matching,build,still_current,retrieve,scalar_oracle

def test_packed_symbol_equality_exhaustive_small():
    for a in range(64):
        for b in range(64):
            p=pack((a,b),2,64);q=pack((b,a),2,64)
            assert matching(p,q,2,6)==2*int(a==b)

def test_live_receipts_exact_and_stale_refusal():
    g=random.Random(42);d=SBCVSAShardedHippocampus(shard_capacity=10)
    q=[tuple(g.randrange(64) for _ in range(16)) for _ in range(4)]
    for i in range(10):d.store_composite_episode(q if i==0 else [tuple(g.randrange(64) for _ in range(16)) for _ in range(4)])
    s=build(d);r=retrieve(s,q)
    assert all(r[k]==v for k,v in scalar_oracle(d,q).items()) and still_current(d,s)
    d.store_composite_episode(q);assert not still_current(d,s)
    assert 0 not in retrieve(build(d),q)["top_episode_ids"]

def test_missing_membership_and_missing_source_fail_closed():
    d=SBCVSAShardedHippocampus();q=[(1,)*16]*4
    d.store_composite_episode(q);d.shard_buckets[1].clear()
    with pytest.raises(ValueError):build(d)
    d=SBCVSAShardedHippocampus();d.store_composite_episode(q);d.episode_slot_codes.clear()
    with pytest.raises(ValueError):build(d)
