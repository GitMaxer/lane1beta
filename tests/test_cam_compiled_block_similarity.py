import random
from ziwago.research.cam_compiled_block_similarity import pack_block,packed_similarity
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def test_packed_matches_native_exact():
    rng=random.Random(67)
    for n,bl in ((8,1),(8,7),(16,64),(31,129),(64,256)):
        h=SBCVSAShardedHippocampus(n_blocks=n,block_len=bl)
        for _ in range(80):
            a=tuple(rng.randrange(bl) for _ in range(n));b=tuple(rng.randrange(bl) for _ in range(n))
            pa,pb=pack_block(a,n,bl),pack_block(b,n,bl)
            for sparse in (False,True):
                assert packed_similarity(pa,pb,n,bl,sparse_activity=sparse)==h.block_similarity(a,b,sparse_activity=sparse)
