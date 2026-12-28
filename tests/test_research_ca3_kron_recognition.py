import torch
from ziwago.research.ca3_kron_recognition import score,kron_update,feature
def test_scalar_projection_and_actual_observed_erase():
    w=torch.zeros(8,8);x=torch.tensor([1.,-1.]*4);v=-x
    a=kron_update(w,x,v);assert abs(score(a,x,v)-1)<1e-6
    b=kron_update(a,x,v,target=0);assert abs(score(b,x,v))<1e-6
    assert not b.diag().count_nonzero()
def test_masked_feature_inner_product_controls_other_pair_interference():
    g=torch.Generator().manual_seed(7);k=torch.where(torch.rand(8,generator=g)>.5,1.,-1.);v=-k
    x=torch.roll(k,2);y=torch.roll(v,1);w=torch.zeros(8,8);a=feature(k,v);b=feature(x,y)
    out=kron_update(w,k,v)
    assert abs(score(out,x,y)-float((a*b).sum()/a.square().sum()))<1e-6
