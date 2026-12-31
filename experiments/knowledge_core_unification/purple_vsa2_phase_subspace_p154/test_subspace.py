import torch
from .subspace import Subspace

def test_causal_rank_two_and_norm():
    R=Subspace('opposite');a=torch.tensor([1.,0.,0.]);b=torch.tensor([0.,1.,0.]);x=torch.tensor([1.,1.,1.]);assert torch.equal(R.credit(a,'eos'),a);assert torch.equal(R.credit(b,'eos'),b);y=R.credit(x,'content');assert torch.allclose(y[:2],torch.zeros(2),atol=1e-6);assert torch.allclose(y.norm(),x.norm());assert R.records[-1]['rank']==2

def test_fallback_identical():
    R=Subspace('pooled');a=torch.tensor([1.,0.]);R.credit(a,'content');R.credit(a,'eos');assert torch.equal(R.credit(a,'content'),a);assert not R.records[-1]['applied']
