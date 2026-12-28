import torch
from ziwago.research.certified_ca3_weights import QuantizedWeight,certify
from ziwago.research.noisy_ca3_recurrence import noisy_recurrence
def test_quant_weight_recurrence_certificate():
    g=torch.Generator().manual_seed(7);w=torch.randn(8,8,generator=g)*.02;w.fill_diagonal_(0.)
    a=torch.randn(8,8,generator=g)*.2;a.fill_diagonal_(0.);seq=torch.zeros_like(w)
    q=torch.sign(torch.randn(32,8,generator=g))
    for bits in (4,8):
        u,v=QuantizedWeight(w,bits),QuantizedWeight(a,bits)
        r=certify(q,u,v,seq,5)
        approx=noisy_recurrence(q,u.unpack(),v.unpack(),seq,5).bool();truth=noisy_recurrence(q,w,a,seq,5).bool()
        assert torch.equal(r["pred"],approx)
        assert bool((r["pred"][r["certified"]]==truth[r["certified"]]).all())
