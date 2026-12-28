import hashlib
import torch
import pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
def test_exact_teacher_archive_future_append_and_retract():
    vocab=tuple(range(19));coords="ab"*32;g=torch.Generator().manual_seed(7);cs=[]
    for i in range(3):
        x=torch.randn(2,12,generator=g);t=torch.tensor([i+1,18])
        c=TrainingCapture(str(i),str(i),"old_train",f"{i+1:02x}"*32,vocab,coords,x,t,2,6,0)
        w=torch.tensor([1.,.5],dtype=torch.float64);cs.append((c,w,receipt(c,w)))
    ledger=WeightedTeacherLedger(vocab,coords,12);ledger.revise(add=tuple(cs[:2]),expected_sha256=ledger.sha256())
    blob=pack(ledger);sha=hashlib.sha256(blob).hexdigest();r=restore(blob,vocab,coords,sha)
    assert r.sha256()==ledger.sha256() and torch.equal(r.solve().materialize(),ledger.solve().materialize())
    for op,items in (("add",(cs[2],)),("retract",(("0",cs[0][2]),))):
        x=ledger.revise(**{op:items},expected_sha256=ledger.sha256());y=r.revise(**{op:items},expected_sha256=r.sha256())
        assert torch.equal(x.materialize(),y.materialize()) and r.sha256()==ledger.sha256()
    with pytest.raises(ValueError):restore(blob,vocab,"cd"*32,sha)
    with pytest.raises(ValueError):restore(blob[:-1]+bytes([blob[-1]^1]),vocab,coords,sha)

def test_no_truncation_weak_direction_survives_future_native_row():
    from ziwago.research.weighted_native_projector import fit_weighted
    vocab=tuple(range(7));coords="fe"*32
    # Deliberately unequal covariance scales, exact row receipts retained.
    x1=torch.tensor([[1.e6,0.,0.],[0.,2**.5,0.]],dtype=torch.float32)
    y1=torch.tensor([1,2]);w1=torch.ones(2,dtype=torch.float64)
    x2=torch.tensor([[0.,1.,1.]],dtype=torch.float32);y2=torch.tensor([3]);w2=torch.ones(1,dtype=torch.float64)
    a=TrainingCapture("weak","weak","old_train","01"*32,vocab,coords,x1,y1,2,6,0)
    b=TrainingCapture("later","later","new_train","02"*32,vocab,coords,x2,y2,1,3,0)
    l=WeightedTeacherLedger(vocab,coords,3);l.revise(add=((a,w1,receipt(a,w1)),),expected_sha256=l.sha256())
    blob=pack(l);r=restore(blob,vocab,coords,hashlib.sha256(blob).hexdigest())
    out=r.revise(add=((b,w2,receipt(b,w2)),),expected_sha256=r.sha256())
    ref=fit_weighted(torch.cat((x1,x2)),torch.cat((y1,y2)),vocab,weights=torch.cat((w1,w2)))
    assert torch.allclose(out.materialize(),ref,atol=1e-6,rtol=0.)
    assert out.materialize()[1].abs().max()>0.1
