import torch,pytest
from ziwago.research.ridge_validation import solve,gcv,group_validate
def test_dual_weighted_matches_primal():
    x=torch.randn(6,10,dtype=torch.float64);y=torch.randn(6,4,dtype=torch.float64);w=torch.arange(1,7,dtype=torch.float64);w=w/w.mean()
    a=solve(x,y,.1,w);b=torch.linalg.solve(x.T@(x*w[:,None])+.1*torch.eye(10,dtype=x.dtype),x.T@(y*w[:,None]))
    assert torch.allclose(a,b,atol=1e-12,rtol=1e-12)
def test_train_group_cv():
    x=torch.randn(12,5);labels=torch.tensor([0,1,2]*4);y=torch.nn.functional.one_hot(labels,3).double()-1/3;p=torch.tensor([0,1,2]*4)
    a,rows=group_validate(x,y,p,[str(i//3) for i in range(12)])
    assert len(rows)==24 and a["totals"]==[4,4,4]
    b,rows=gcv(x,y);assert len(rows)==6 and b["gcv"]>=0
    with pytest.raises(ValueError):group_validate(x,y,p,["one"]*12)
