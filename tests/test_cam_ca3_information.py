"""Analytic local soft mutual-information derivative against autograd."""
import torch,pytest
from ziwago.research.cam_ca3_information import information_update

def test_local_information_analytic():
    c=torch.tensor([[3.,5.,4.],[5.,7.,6.]],dtype=torch.float64)
    s=torch.tensor([[.8,2.4,1.],[3.1,4.7,4.9]],dtype=torch.float64)
    xi=torch.tensor([1.,-1.,1.]);field=torch.tensor([.2,-.4,.8])
    nc,ns,sup,info,g,mi=information_update(c,s,xi,field)
    f=field.double().requires_grad_();p=torch.sigmoid(2*f);y=(xi>0).long();one=torch.nn.functional.one_hot(y,2).T.double()
    cc=.95*c+one;ss=.95*s+one*p[None,:];C=cc.sum(0);q=ss.sum(0)/C;conditional=ss/cc
    H=lambda a:-(a*a.log()+(1-a)*torch.log1p(-a))
    loss=(C*(H(q)-(cc/C[None,:]*H(conditional)).sum(0))).sum()
    assert torch.allclose(torch.autograd.grad(loss,f)[0],info,atol=1e-12,rtol=0.)
    assert bool(((g*sup)>=0).all()) and bool(((g-sup).abs()<=.25*sup.abs()+1e-12).all())
    assert torch.equal(cc,nc) and torch.equal(ss,ns)

def test_reject_invalid_soft_statistics():
    with pytest.raises(ValueError):
        information_update(torch.ones(2,2,dtype=torch.float64),torch.zeros(2,2,dtype=torch.float64),torch.ones(2),torch.zeros(2))
