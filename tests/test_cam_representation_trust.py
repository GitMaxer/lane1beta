import torch
from ziwago.research.cam_representation_trust import bounded_step

def test_local_representation_actual_rounded_cap():
    g=torch.Generator().manual_seed(7);W=torch.randn(31,16,generator=g)*.2
    update=torch.randn(31,16,generator=g);gain=.1
    native,_=bounded_step(W,update,gain,"native")
    assert torch.equal(native,W.clone().add_(update,alpha=gain).clamp_(-2.,2.))
    half,_=bounded_step(W,update,gain,"half")
    assert torch.equal(half,W.clone().add_(update,alpha=gain*.5).clamp_(-2.,2.))
    trusted,r=bounded_step(W,update,gain,"trust")
    assert 0<r["actual_scale"]<1 and float((trusted.double()-W.double()).norm())<=r["cap"]
