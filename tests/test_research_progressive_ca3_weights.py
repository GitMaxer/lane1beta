import torch
from ziwago.research.progressive_ca3_weights import ProgressiveWeight
from ziwago.research.certified_ca3_weights import certify
from ziwago.research.noisy_ca3_recurrence import noisy_recurrence
def test_progressive_native_weight_bound():
    g=torch.Generator().manual_seed(7);w=torch.randn(64,64,generator=g)*.01;w.fill_diagonal_(0.)
    a=torch.randn(64,64,generator=g)*.05;a.fill_diagonal_(0.);seq=torch.zeros_like(w);q=torch.sign(torch.randn(16,64,generator=g))
    u,v=ProgressiveWeight(w),ProgressiveWeight(a);r=certify(q,u,v,seq,5)
    assert torch.equal(r["pred"],noisy_recurrence(q,u.unpack(),v.unpack(),seq,5).bool())
    truth=noisy_recurrence(q,w,a,seq,5).bool()
    assert bool((r["pred"][r["certified"]]==truth[r["certified"]]).all())
