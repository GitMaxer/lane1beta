import dataclasses
import pytest
import torch

from tools.probes.deep_research.weighted_source_rows import (
    WeightedSourceLedger, capture_rows, solve_archive, certify_winner,
)

SCOPE="1"*64
COORD="2"*64
VOCAB=(90,5,7,10,20)
SRC="3"*64


def row(key,x,y,w=None,scope=SCOPE):
    x=torch.tensor(x,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.int64)
    w=torch.ones(len(x),dtype=torch.float64) if w is None else torch.tensor(w,dtype=torch.float64)
    return capture_rows(key,SRC,COORD,scope,x,y,w)


def fresh(vocab=VOCAB,width=3):
    return WeightedSourceLedger(SCOPE,COORD,vocab,width,ridge=.01)


def add(l,*rows):
    return l.revise(expected_sha256=l.archive().receipt,add=tuple((z,z.receipt) for z in rows))


def dense(x,y,w):
    x=torch.tensor(x,dtype=torch.float64)
    y=torch.tensor([[float(t==v)-1/len(VOCAB) for v in VOCAB] for t in y],dtype=torch.float64)
    w=torch.tensor(w,dtype=torch.float64)
    return torch.linalg.solve(x.T@(x*w[:,None])+.01*torch.eye(3,dtype=torch.float64),
                              x.T@(y*w[:,None])).float()


def test_original_weighted_rows_append_retract_and_history():
    l=fresh()
    a=row("A",[[1,2,-1],[0,2,1]],[90,5],[.5,2])
    b=row("B",[[3,0,1]],[7],[3])
    f1=add(l,a)
    old=l.archive()
    f2=add(l,b)
    torch.testing.assert_close(f2.materialize(),dense([[1,2,-1],[0,2,1],[3,0,1]],[90,5,7],[.5,2,3]),atol=2e-7,rtol=0)
    assert torch.equal(f2.materialize()[:,3],f2.materialize()[:,4])
    f3=l.revise(expected_sha256=l.archive().receipt,retract=(("A",a.receipt),))
    assert f3.values==add(fresh(),b).values
    assert f3.common==add(fresh(),b).common
    assert solve_archive(old,expected_sha256=old.receipt,scope=SCOPE,coordinates=COORD).receipt==f1.receipt
    assert l.archive().version==3 and l.archive().used==("A","B")
    final=l.archive()
    with pytest.raises(ValueError): add(l,a)
    with pytest.raises(ValueError): l.revise(expected_sha256=old.receipt,add=((a,a.receipt),))
    assert l.archive() is final


def test_source_and_snapshot_input_output_do_not_alias():
    x=torch.tensor([[1.,2.,3.]])
    y=torch.tensor([90])
    w=torch.tensor([1.],dtype=torch.float64)
    z=capture_rows("A",SRC,COORD,SCOPE,x,y,w)
    l=fresh(); f=add(l,z); digest=l.archive().receipt
    x.zero_(); y.zero_(); w.zero_()
    f.materialize().zero_()
    assert l.archive().receipt==digest
    assert solve_archive(l.archive(),expected_sha256=digest,scope=SCOPE,coordinates=COORD).receipt==f.receipt
    assert isinstance(z.features,bytes)


@pytest.mark.parametrize("kind",["wrong_scope","wrong_receipt","tamper","bad_target","duplicate","wrong_dtype","nonfinite","empty","wrong_archive","stale_archive","dead_retract","fail_solve"])
def test_negative_controls_transaction(kind):
    l=fresh(); a=row("A",[[1,2,3]],[90]); add(l,a)
    before=l.archive()
    b=row("B",[[3,2,1]],[5])
    with pytest.raises(ValueError):
        if kind=="wrong_scope": add(l,row("B",[[3,2,1]],[5],scope="9"*64))
        elif kind=="wrong_receipt": l.revise(expected_sha256=before.receipt,add=((b,"9"*64),))
        elif kind=="tamper": l.revise(expected_sha256=before.receipt,add=((dataclasses.replace(b,features=b.features[:-1]),b.receipt),))
        elif kind=="bad_target": add(l,row("B",[[3,2,1]],[99]))
        elif kind=="duplicate": add(l,b,b)
        elif kind=="wrong_dtype": capture_rows("B",SRC,COORD,SCOPE,torch.ones((1,3),dtype=torch.float64),torch.tensor([5]),torch.ones(1,dtype=torch.float64))
        elif kind=="nonfinite": row("B",[[float("nan"),1,2]],[5])
        elif kind=="empty": l.revise(expected_sha256=before.receipt,retract=(("A",a.receipt),))
        elif kind=="wrong_archive": solve_archive(before,expected_sha256=before.receipt,scope="9"*64,coordinates=COORD)
        elif kind=="stale_archive": solve_archive(before,expected_sha256="9"*64,scope=SCOPE,coordinates=COORD)
        elif kind=="dead_retract": l.revise(expected_sha256=before.receipt,retract=(("A",a.receipt),("A",a.receipt)))
        elif kind=="fail_solve": add(l,row("B",[[3e38,2,1]],[5],[1e308]))
    assert l.archive() is before


def test_full_vocab_folded_certificate_ties_and_budget():
    vocab=tuple(range(50257))
    l=fresh(vocab,2)
    a=row("A",[[1,0],[0,1]],[23,11])
    f=add(l,a)
    assert len(f.support)==2 and len(f.common)==8
    for x in (torch.tensor([1.,0.]),torch.tensor([0.,1.]),torch.tensor([2.,1.])):
        r=certify_winner(f,x,expected_sha256=f.receipt)
        assert r["certified"] and not r["execution_permitted"]
        assert r["winner_index"]==int((x@f.materialize()).argmax())
    r=certify_winner(f,torch.tensor([-1.,-1.]),expected_sha256=f.receipt)
    assert not r["certified"] and r["winner_token"] is None
    r=certify_winner(f,torch.zeros(2),expected_sha256=f.receipt)
    assert not r["certified"]
    with pytest.raises(ValueError): f.materialize(max_bytes=32)
    with pytest.raises(ValueError): certify_winner(f,torch.ones(2),expected_sha256="9"*64)
    with pytest.raises(ValueError): certify_winner(f,torch.tensor([1e-40,1.]),expected_sha256=f.receipt)


def test_dual_budget_preflight_and_finite():
    l=fresh(VOCAB,4096)
    x=torch.ones((1024,4096),dtype=torch.float32)
    z=capture_rows("A",SRC,COORD,SCOPE,x,torch.full((1024,),90),torch.ones(1024,dtype=torch.float64))
    before=l.archive()
    with pytest.raises(ValueError,match="workspace"): add(l,z)
    assert l.archive() is before


def test_pinned_deep_weighted_dual_reference():
    """Independent V326 weighted dual formula, with ordered vocabulary."""
    x=torch.tensor([[1.,2.,-3.],[2.,-1.,1.],[1.,0.,4.]],dtype=torch.float32)
    y=torch.tensor([5,90,5],dtype=torch.int64)
    w=torch.tensor([.25,1.7,2.4],dtype=torch.float64)
    z=capture_rows("source",SRC,COORD,SCOPE,x,y,w)
    f=add(fresh(),z)
    s=w.sqrt()
    a=x.double()*s[:,None]
    k=a@a.T
    k.diagonal().add_(.01)
    labels=torch.tensor([VOCAB.index(t) for t in y.tolist()])
    support=torch.unique(labels,sorted=True)
    rhs=(-s[:,None]/len(VOCAB)).expand(-1,len(support)).clone()
    rhs[torch.arange(len(labels)),torch.searchsorted(support,labels)]+=s
    chol=torch.linalg.cholesky(k)
    ref=(a.T@torch.cholesky_solve(rhs,chol)).float()
    common=(a.T@torch.cholesky_solve((-s/len(VOCAB))[:,None],chol))[:,0].float()
    assert f.support==tuple(support.tolist())
    torch.testing.assert_close(f.materialize()[:,list(f.support)],ref,atol=0,rtol=0)
    torch.testing.assert_close(f.materialize()[:,2],common,atol=0,rtol=0)
    assert certify_winner(f,x[0],expected_sha256=f.receipt)["execution_permitted"] is False
