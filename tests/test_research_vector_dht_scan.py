import random
import pytest
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.packed_dht_scan import scalar_oracle
from ziwago.research.vector_dht_scan import compile_dht,current,retrieve

def test_full_vector_exact_and_immutable():
    d=SBCVSAShardedHippocampus(shard_capacity=20);g=random.Random(67)
    q=[tuple(g.randrange(64) for _ in range(16)) for _ in range(4)]
    for i in range(20):d.store_composite_episode(q if i%2==0 else [tuple(g.randrange(64) for _ in range(16)) for _ in range(4)],salience=(i%3)*.2)
    s=compile_dht(d)
    for k in (1,5,50):
        assert all(retrieve(s,q,k)[key]==v for key,v in scalar_oracle(d,q,k).items())
    assert current(d,s)
    for a in (s.ids,s.codes,s.salience):
        with pytest.raises(ValueError):a.setflags(write=True)
    d.store_composite_episode(q)
    assert not current(d,s)

def test_empty_and_sparse_inactivity():
    d=SBCVSAShardedHippocampus();q=[tuple((32+i*3)%64 for i in range(16))]*4
    s=compile_dht(d);assert retrieve(s,q)["top_episode_ids"]==[]
    d.store_composite_episode(q);s=compile_dht(d)
    assert retrieve(s,q)["top_shard_hits"]==[3]
