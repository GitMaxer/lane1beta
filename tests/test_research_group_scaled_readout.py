import torch
from ziwago.research.group_scaled_readout import GroupReadout
def test_train_scale_and_resource_ablation():
    g=torch.Generator().manual_seed(7);x=torch.randn(20,12,generator=g);y=torch.nn.functional.one_hot(torch.arange(20)%4,4).float()
    a=GroupReadout(x,y,4,0.);q=x.clone();q[:,:4]+=100.
    assert torch.equal(a.predict(x),a.predict(q))
    assert torch.equal(a.mean,x.mean(0))
    before=a.mean.clone();a.predict(q);assert torch.equal(before,a.mean)
