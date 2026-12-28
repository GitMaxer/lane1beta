import pytest
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.cam_compiled_ppr import compile_native_adjacency,compiled_ppr_trial

def test_actual_native_compiled_exact_and_stale():
    d=SBCVSAShardedHippocampus(shard_capacity=8)
    for i in range(4):d.store_composite_episode([((i+j)%64,)*16 for j in range(4)])
    index=compile_native_adjacency(d,disposable=True)
    with compiled_ppr_trial(index,mode="observe",disposable=True):
        a=d.ppr_associative_recall(seed_episode_ids=[0],top_k=3)
    with compiled_ppr_trial(index,mode="compiled",disposable=True) as rows:
        b=d.ppr_associative_recall(seed_episode_ids=[0],top_k=3)
    assert a==b and rows and rows[0]["prebuilt_nodes"]==4
    d._evict_episode(0)
    with pytest.raises(ValueError):
        with compiled_ppr_trial(index,mode="compiled",disposable=True):pass

def test_invalid_allowed_adjacency():
    d=SBCVSAShardedHippocampus();d.store_composite_episode([(j,)*16 for j in range(4)])
    with pytest.raises(ValueError):compile_native_adjacency(d,allowed=(99,),disposable=True)
