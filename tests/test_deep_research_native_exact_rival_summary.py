import pytest
import torch
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_exact_rival_summary import ExactRivalSummary

@pytest.mark.parametrize("seed",range(3))
def test_exact_summary_full_vocabulary(seed):
    rng=torch.Generator().manual_seed(seed)
    W=torch.randn(11,101,generator=rng)
    x=torch.randn(8,11,generator=rng)
    y=torch.tensor([0,1,1,2,100,47,98,57])
    g=CoupledMarginGuard(W,x,y,0)
    for cols in ([0],[2,100],[0,2,47,57,100],list(range(101))):
        s=ExactRivalSummary(g,cols,block=7)
        for _ in range(3):
            ds=torch.randn((len(x),len(cols)),generator=rng,dtype=torch.double)
            assert s.margin_scale(ds)==g._margin_scale(cols,ds)
            replacement=g.scores[:,cols]+ds
            after=g.scores.clone();after[:,cols]=replacement
            assert s.rounded_shortfalls(replacement)==g._shortfalls(after)
    s=ExactRivalSummary(g,[0],block=7);g.scores=g.scores.clone()
    with pytest.raises(RuntimeError):s.margin_scale(torch.zeros(len(x),1))

def test_summary_invalid_and_mutation():
    W=torch.zeros(2,3);x=torch.ones(2,2);y=torch.tensor([0,1]);g=CoupledMarginGuard(W,x,y,0)
    with pytest.raises(ValueError):ExactRivalSummary(g,[1,1])
    s=ExactRivalSummary(g,[1]);g.scores[0,0]=1.
    with pytest.raises(RuntimeError):s.rounded_shortfalls(torch.zeros(2,1))

def test_candidate_preview_parity():
    from tools.probes.deep_research.native_margin_slab_candidate import select_slab_candidate
    rng=torch.Generator().manual_seed(6421)
    W=torch.randn(13,31,generator=rng)*.02
    x=torch.randn(4,13,generator=rng)*.02;y=torch.tensor([0,5,7,9])
    g=CoupledMarginGuard(W,x,y,0)
    read=torch.randn(13,generator=rng)
    Q=torch.linalg.svd(x.double(),full_matrices=False)[2].T
    ref=read.double()-Q@(Q.T@read.double())
    raw=read.double()*float(ref.norm()/read.double().norm())
    s=read@W;coefs={8:.01,0:-.01,5:-.01}
    radii={c:1. for c in coefs}
    d,a=select_slab_candidate(g,W,read,s,8,0,coefs,raw,ref,radii)
    q,b=select_slab_candidate(g,W,read,s,8,0,coefs,raw,ref,radii,preview_mode="exact_summary")
    assert a==b
    assert torch.equal(d,q)
