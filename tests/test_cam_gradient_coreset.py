"""Exact factored Gram and bounded cardinality refinement."""
import torch,pytest
from ziwago.research.cam_gradient_coreset import gradient_gram,select_coreset,objective

def test_factored_local_gram():
    torch.manual_seed(281);X=torch.randn(9,8);W=torch.randn(8,5);target=torch.arange(9)%5
    K,E,L=gradient_gram(X,W,target)
    G=torch.stack([torch.outer(x.double(),e.double()).flatten() for x,e in zip(X,E)])
    assert torch.allclose(K,G@G.T,rtol=0.,atol=1e-10)
    ids,receipt=select_coreset(K,3)
    assert len(ids)==len(set(ids))==3 and receipt["final_objective"]<=receipt["greedy_objective"]
    assert objective(K,list(ids),3)==pytest.approx(float((G[list(ids)].sum(0)-G.sum(0)/3).square().sum()))

def test_full_selection_exact():
    K=torch.eye(6,dtype=torch.float64);ids,r=select_coreset(K,6)
    assert ids==tuple(range(6)) and r["final_objective"]==0.

def test_invalid_gram():
    with pytest.raises(ValueError):select_coreset(torch.ones(2,2),1)
