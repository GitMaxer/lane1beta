import torch
from ziwago.research.weighted_native_projector import fit_weighted
def test_weighted_native_dual_full_competitors_and_residual():
    g=torch.Generator().manual_seed(7);x=torch.randn(8,12,generator=g);v=list(range(19));y=torch.tensor([1,2,7,1,2,5,7,4]);w=torch.linspace(.1,1.,8);a=torch.randn(12,19,generator=g)
    for anchor in (None,a):
        out=fit_weighted(x,y,v,ridge=.2,weights=w,anchor=anchor,block=3)
        xx=x.double();yy=torch.nn.functional.one_hot(y,len(v)).double()-1./len(v)
        G=xx.T@(w.double()[:,None]*xx)+.2*torch.eye(12,dtype=torch.float64)
        rhs=xx.T@(w.double()[:,None]*yy)
        if anchor is not None:rhs+=.2*anchor.double()
        ref=torch.linalg.solve(G,rhs).float()
        assert torch.allclose(out,ref,atol=1e-6,rtol=0.)
