import torch
from ziwago.research.subspace_projector import SubspaceProjector

def test_low_rank_centered_ridge_matches_dense_with_unseen_columns():
    g=torch.Generator().manual_seed(7);basis=torch.randn(32,3,generator=g,dtype=torch.float64);x=torch.randn(12,3,generator=g,dtype=torch.float64)@basis.T
    ids=tuple(range(10));targets=[2,4,7]*4;a=SubspaceProjector(32,ids)
    for f,t in zip(x,targets):a.observe(f,t)
    yy=torch.tensor([[float(t==v)-.1 for v in ids] for t in targets],dtype=torch.float64)
    ref=torch.linalg.solve(x.T@x+.001*torch.eye(32,dtype=torch.float64),x.T@yy)
    assert a.report()["rank"]==3 and a.tensor_bytes()<a.report()["dense_stats_bytes"]
    assert torch.allclose(a.solve(),ref,atol=1e-8,rtol=0)

def test_rank_grows_and_unseen_centers_equal():
    a=SubspaceProjector(4,(1,2,3,4))
    a.observe(torch.tensor([1.,0.,0.,0.]),1);a.observe(torch.tensor([0.,1.,0.,0.]),2)
    assert a.report()["rank"]==2
    assert torch.equal(a.solve()[:,2],a.solve()[:,3])
