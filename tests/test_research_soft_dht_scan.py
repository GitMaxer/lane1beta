import numpy as np
from ziwago.research.soft_dht_scan import quantizer_values,retrieve
from ziwago.research.vector_dht_scan import compile_dht,retrieve as exact
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def test_offset_unwrap_extremes_not_neighbors():
    a=np.array([0,3,6,9,12,15,18,21,24,27,30,33,36,39,42,45],dtype=np.uint8)
    b=(a.astype(int)+63)%64
    assert np.all(quantizer_values(a,64)==0)
    assert np.all(quantizer_values(b,64)==63)

def test_radius_one_exact_and_near_bins_recovered():
    d=SBCVSAShardedHippocampus()
    q=tuple((10+i*3)%64 for i in range(16));neighbor=tuple((v+1)%64 for v in q)
    d.store_composite_episode([q]*4);s=compile_dht(d)
    assert retrieve(s,[q]*4,radius=1)==exact(s,[q]*4)
    assert retrieve(s,[neighbor]*4,radius=2)["top_scores"][0]>retrieve(s,[neighbor]*4,radius=1)["top_scores"][0]
