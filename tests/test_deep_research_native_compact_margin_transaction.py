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

def test_native_preview_mismatch_restores_compact_cache_and_W(monkeypatch):
    from tools.probes.deep_research.native_coupled_margin_projector import coupled_local_delta,reference_basis
    from tools.probes.deep_research import native_margin_slab_candidate as candidate
    w=torch.tensor([[.3,.2,-.7,.1],[0.,0.,0.,0.],[0.,0.,0.,0.]],dtype=torch.float64)
    wide=torch.tensor([[1.,0.,0.]],dtype=w.dtype)
    X=torch.cat([wide,torch.tensor([[0.,1.,0.]],dtype=w.dtype)])
    g=CompactMarginTransaction(w,X,torch.tensor([0,0]),3)
    read=torch.tensor([1.,2.,1.],dtype=w.dtype);q=reference_basis(wide)
    old=w.clone();scores=g.scores.clone()
    original=candidate.select_slab_candidate
    def false_preview(*args,**kw):
        d,r=original(*args,**kw)
        r["preview"][r["chosen"]]["scale"]+=.01
        return d,r
    monkeypatch.setattr(candidate,"select_slab_candidate",false_preview)
    with pytest.raises(RuntimeError,match="preview/rounded"):
        coupled_local_delta(w,read,read@w,2,3,gain=.2,anchor_norms=w.norm(dim=0).clamp_min(.1),
                            guard=g,q=q,direction_policy="slab",preview_mode="exact_summary")
    assert torch.equal(w,old) and torch.equal(g.scores,scores) and g.check(w)["transactions"]==0
