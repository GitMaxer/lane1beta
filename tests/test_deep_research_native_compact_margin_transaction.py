import pytest
import torch
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_compact_margin_transaction import CompactMarginTransaction
from tools.probes.deep_research.native_exact_rival_summary import ExactRivalSummary

@pytest.mark.parametrize("seed",range(3))
def test_exact_transaction_receipts_and_cache(seed):
    r=torch.Generator().manual_seed(seed)
    W=torch.randn(11,101,generator=r)*.1
    x=torch.randn(8,11,generator=r)*.1
    y=torch.tensor([0,2,7,0,9,10,31,99])
    A=W.clone();B=W.clone()
    a=CoupledMarginGuard(A,x,y,0);b=CompactMarginTransaction(B,x,y,0)
    for i in range(10):
        cols=sorted({0,i+1,99-i})
        d={c:torch.randn(11,generator=r,dtype=torch.double)*.01 for c in cols}
        rad={c:float(W[:,c].double().norm())*1.25 for c in cols}
        assert a.apply(A,d,rad)==b.apply(B,d,rad)
        assert torch.equal(A,B)
        assert torch.equal(a.scores,b.scores)
    assert a.check(A)==b.check(B)

def test_score_checkpoint_and_stale_summary():
    W=torch.zeros(3,5);W[1,:]=.1
    x=torch.eye(3);y=torch.tensor([1,0,3])
    g=CompactMarginTransaction(W,x,y,0)
    # Choose feasible source direction for one target and restore.
    cols=[2];before=W.clone();s=g.scores.clone();p=g.score_checkpoint(cols)
    summary=ExactRivalSummary(g,cols)
    g.apply(W,{2:torch.zeros(3)},{2:1.})
    with pytest.raises(RuntimeError):summary.margin_scale(torch.zeros(3,1))
    W.copy_(before);g.restore_score_checkpoint(W,p)
    assert torch.equal(s,g.scores) and g.check(W)["transactions"]==0
    with pytest.raises(ValueError):g.restore_score_checkpoint(W,p)
    bad={2:torch.tensor([float("nan"),0.,0.])}
    with pytest.raises(ValueError):g.apply(W,bad,{2:1.})
    assert torch.equal(W,before) and torch.equal(g.scores,s)

def test_foreign_touch_and_whole_table_check():
    W=torch.randn(3,7)*.1;x=torch.eye(3);y=torch.tensor([1,0,3])
    g=CompactMarginTransaction(W,x,y,0);s=g.scores.clone()
    W[0,2]+=1.
    with pytest.raises(RuntimeError):g.apply(W,{2:torch.zeros(3)},{2:5.})
    assert torch.equal(s,g.scores)
    with pytest.raises(RuntimeError):g.check(W)
