import torch
import hashlib
import pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_factor import WeightedTeacherFactor
def test_block_append_retract_and_stale_receipt():
    l=WeightedTeacherLedger(tuple(range(11)),"c"*64,9);g=torch.Generator().manual_seed(5);p=WeightedTeacherFactor()
    def cap(key):
        x=torch.randn(3,9,generator=g);y=torch.randint(11,(3,),generator=g);c=TrainingCapture(key,key,"old_train",hashlib.sha256(key.encode()).hexdigest(),l.vocab,l.coordinates,x,y,len(x),len(x),0);w=torch.rand(3,generator=g).double()+.25;return c,w,receipt(c,w)
    a=cap("a");b=cap("b");c=cap("c")
    for rows,reason in [((a,),"rebuild"),((b,c),"append_block")]:
        prior=p.ledger_sha;fold=l.revise(add=rows,expected_sha256=l.sha256());z,r=p.update(l,expected_previous_sha=prior)
        assert r["method"]==reason and torch.allclose(z.materialize(),fold.materialize(),atol=1e-7,rtol=1e-7)
    with pytest.raises(ValueError):p.update(l,expected_previous_sha=None)
    prev=p.ledger_sha;fold=l.revise(retract=(("b",b[2]),),expected_sha256=l.sha256());z,r=p.update(l,expected_previous_sha=prev)
    assert r["method"]=="rebuild" and torch.equal(z.materialize(),fold.materialize())

    p.factor[0,0]+=1
    with pytest.raises(ValueError):p.update(l,expected_previous_sha=p.ledger_sha)
