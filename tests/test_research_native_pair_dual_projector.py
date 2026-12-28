import torch
import pytest
from ziwago.research.native_pair_dual_projector import fit_pair_dual
from ziwago.research.pair_contrast_projector import fit_contrast
def test_full_vocab_pair_dual_reference_and_collision():
    g=torch.Generator().manual_seed(7);x=torch.randn(8,12,generator=g);v=list(range(19));y=torch.tensor([1,2,7,1,2,5,7,4]);pairs=((0,1),(3,4),(2,5))
    a=fit_pair_dual(x,y,v,pairs,strength=.5,ridge=.2,block=3)
    b,_=fit_contrast(x,y,v,pairs,strength=.5,ridge=.2)
    assert torch.allclose(a,b.float(),atol=1e-6,rtol=0.)
    x[1]=x[0]
    with pytest.raises(ValueError):fit_pair_dual(x,y,v,pairs)
