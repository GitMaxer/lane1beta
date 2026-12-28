import torch
from ziwago.research.online_projector import OnlineProjector

def test_rls_matches_dense_centered_ridge():
    g=torch.Generator().manual_seed(7);x=torch.randn(9,5,generator=g);ids=(3,5,7);y=[3,5,7]*3
    a=OnlineProjector(5,ids,"rls")
    for f,t in zip(x,y):a.observe(f,t)
    yy=torch.tensor([[float(t==v)-1/3 for v in ids] for t in y],dtype=torch.float64)
    xx=x.double();ref=torch.linalg.solve(xx.T@xx+.001*torch.eye(5,dtype=torch.float64),xx.T@yy)
    assert torch.allclose(a.w,ref,atol=1e-8,rtol=0)

def test_delta_exact_current_feature_target():
    a=OnlineProjector(4,(1,2),"delta");x=torch.tensor([1.,2.,3.,4.]);a.observe(x,2)
    assert torch.allclose(x.double()@a.w,torch.tensor([-.5,.5],dtype=torch.float64))
    a.observe(x,1)
    assert torch.allclose(x.double()@a.w,torch.tensor([.5,-.5],dtype=torch.float64))
