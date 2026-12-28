import torch
from ziwago.research.pair_contrast_projector import fit_contrast
def test_delta_rows_match_explicit_augmented_objective():
    x=torch.tensor([[1.,2.],[1.,1.],[2.,1.]])
    y=torch.tensor([0,1,0]);w,_=fit_contrast(x,y,[0,1],[(0,1)],strength=4.)
    a=x.double();b=torch.tensor([[.5,-.5],[-.5,.5],[.5,-.5]],dtype=torch.float64)
    a=torch.cat((a,2*(a[0]-a[1])[None]));b=torch.cat((b,2*(b[0]-b[1])[None]))
    ref=torch.linalg.solve(a.T@a+.001*torch.eye(2,dtype=torch.float64),a.T@b)
    assert torch.allclose(w,ref,atol=1e-10)
def test_indistinguishable_features_cannot_be_separated():
    x=torch.ones(2,2);y=torch.tensor([0,1]);w,r=fit_contrast(x,y,[0,1],[(0,1)],strength=4.)
    assert r[0]["feature_norm"]==0 and r[0]["target_norm"]>0
    assert torch.equal((x.double()@w)[0],(x.double()@w)[1])
