import torch
from experiments.knowledge_core_unification.purple_vsa2_paired_onset_credit_p260.projection import plan
def test_same_episode_margin_and_norm():
    r=torch.Generator().manual_seed(260)
    for _ in range(20):
        h=torch.randn(8,generator=r,dtype=torch.double);x=torch.randn(8,generator=r,dtype=torch.double);e=torch.randn(5,generator=r,dtype=torch.double);g=.1;p=plan(h,x,e,g,1,0);G=torch.outer(x,e)*g;D=G.clone();D[:,1]+=p['coef']*h;D[:,0]-=p['coef']*h
        assert h@(D[:,1]-D[:,0])>=-1e-9;assert D.norm()<=G.norm()+1e-9;assert abs(float(D.norm())-p['norm'])<1e-8
        if p['base']>=0:assert p['coef']==0 and torch.equal(D,G)
