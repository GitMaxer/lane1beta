import torch
from ziwago.research.native_slow_predictor import SlowPredictorState,SlowDriveModel
def test_causal_pre_observation_and_bounded_current():
    s=SlowPredictorState(8,rank=2,order=4,window=10,seed=8);a=s.before()
    assert a.count_nonzero()==0
    s.observe(torch.ones(8));b=s.before();assert b.count_nonzero()>0 and a.count_nonzero()==0
    x=torch.stack((a,b,b*2,b*3));y=torch.randn(4,5,generator=torch.Generator().manual_seed(7));m=SlowDriveModel(x,y)
    assert m.current(b,2).abs().max()<=2 and m.predict(x).shape==y.shape
