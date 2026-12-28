import torch
from ziwago.research.fd_projector import FDProjector
def test_fd_covariance_psd_and_spectral_bound():
    g=torch.Generator().manual_seed(7);x=torch.randn(20,10,generator=g,dtype=torch.float64)
    f=FDProjector(10,[0,1,2],4)
    for i,r in enumerate(x):f.observe(r,i%3)
    err=x.T@x-f.b.T@f.b;e=torch.linalg.eigvalsh(err)
    assert e[0]>=-1e-10 and e[-1]<=f.delta_sum+1e-10 and len(f.b)<=4

def test_without_shrink_exact_native_centered_ridge():
    g=torch.Generator().manual_seed(8);x=torch.randn(4,10,generator=g,dtype=torch.float64);ids=[0,1,2];targets=[0,1,0,1]
    f=FDProjector(10,ids,5)
    for r,t in zip(x,targets):f.observe(r,t)
    y=torch.tensor([[float(t==v)-1/3 for v in ids] for t in targets],dtype=torch.float64)
    ref=torch.linalg.solve(x.T@x+.001*torch.eye(10,dtype=torch.float64),x.T@y)
    for p in (False,True):assert torch.allclose(f.solve(project_cross=p),ref,atol=1e-8,rtol=0)
