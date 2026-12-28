import numpy as np,pytest
from tools.probes.deep_research_v_shd_native_memory import event_bins,split_indices,BINS,DIM

def test_shd_event_bin_mass_cropped_explicit():
    x,total,cropped=event_bins([0.,.005,.025,1.3],[0,699,350,10])
    assert x.shape==(BINS,DIM) and total==4 and cropped==1
    assert (x>0).sum()==3
    with pytest.raises(ValueError):event_bins([0.],[700])

def test_split_deterministic_disjoint_speakers():
    labels=np.repeat(np.arange(20),4);speakers=np.tile([0,1,2,3],20)
    a=split_indices(labels,speakers,{0,1},2,7);b=split_indices(labels,speakers,{2,3},2,7)
    assert not set(a)&set(b) and a==split_indices(labels,speakers,{0,1},2,7)

def test_prior_sample_exclusion():
    labels=np.repeat(np.arange(20),8);speakers=np.tile([0,1,2,3,0,1,2,3],20)
    a=split_indices(labels,speakers,{0,1},2,7)
    b=split_indices(labels,speakers,{0,1},2,7,exclude=a)
    assert not set(a)&set(b) and len(b)==40
