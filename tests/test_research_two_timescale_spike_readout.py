import torch
from ziwago.research.two_timescale_spike_readout import temporal_features
def test_actual_binary_temporal_order_and_exact_recurrence():
    s=torch.zeros(12,4);s[0,0]=1;s[5,1]=1;s[6,2]=1;s[11,3]=1
    x,e=temporal_features(s,2.,12.)
    assert e<1e-14 and x.shape==(16,) and x[1]>x[0] and x[4+1]>x[4]
    assert not torch.equal(x,temporal_features(s.flip(0),2.,12.)[0])
