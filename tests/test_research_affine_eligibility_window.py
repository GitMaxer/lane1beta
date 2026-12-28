import torch
from ziwago.research.affine_eligibility_window import AffineEligibilityWindow
def test_affine_composition_with_reset_is_associative():
    g=torch.Generator().manual_seed(7);e=torch.randn(32,generator=g,dtype=torch.float64);initial=e.clone();a=AffineEligibilityWindow(32)
    for i in range(25):
        x=torch.rand(32,generator=g,dtype=torch.float64);x[x<.2]=0.;y=torch.randn(32,generator=g,dtype=torch.float64)
        e=x*e+y;a.add(x,y)
    assert torch.allclose(a.apply(initial),e,atol=2e-15,rtol=0.)
    a.reset();assert torch.equal(a.apply(e),e) and a.ticks==0
