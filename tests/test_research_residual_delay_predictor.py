import torch
from ziwago.research.residual_delay_predictor import features,fit_select,predict
def test_train_folds_and_causality():
    z=torch.arange(40.).reshape(10,4);f=features(z,7,"innovation");z[8:]=-50;assert torch.equal(f,features(z,7,"innovation"))
    x=torch.eye(4).repeat(2,1);y=torch.tensor([[1.,-1.],[-1.,1.],[1.,1.],[-1.,-1.]]).repeat(2,1);prior=-y
    w,p=fit_select(x,y,prior,torch.tensor([0]*4+[1]*4),True)
    assert torch.equal(predict(x,prior,w,p,True),y>0)
