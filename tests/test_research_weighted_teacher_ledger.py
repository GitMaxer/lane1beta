import torch
import pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_native_projector import fit_weighted
def test_actual_row_receipt_guard_fold_and_retract():
    vocab=tuple(range(19));coords="ab"*32;g=torch.Generator().manual_seed(7);cs=[]
    for i in range(3):
        x=torch.randn(2,12,generator=g);t=torch.tensor([i+1,18])
        c=TrainingCapture(str(i),str(i),"old_train",f"{i+1:02x}"*32,vocab,coords,x,t,2,6,0)
        w=torch.tensor([1.,.5],dtype=torch.float64);cs.append((c,w,receipt(c,w)))
    ledger=WeightedTeacherLedger(vocab,coords,12)
    out=ledger.revise(add=tuple(cs[:2]),expected_sha256=ledger.sha256())
    x=torch.cat([c.features for c,w,r in cs[:2]]);y=torch.cat([c.targets for c,w,r in cs[:2]]);weights=torch.cat([w for c,w,r in cs[:2]])
    assert torch.allclose(out.materialize(),fit_weighted(x,y,vocab,weights=weights),atol=1e-6,rtol=0.)
    old=ledger.sha256();cs[2][0].features[0,0]+=1
    with pytest.raises(ValueError):ledger.revise(add=(cs[2],),expected_sha256=old)
    assert ledger.sha256()==old
    out=ledger.revise(retract=(("0",cs[0][2]),),expected_sha256=old)
    assert torch.allclose(out.materialize(),fit_weighted(cs[1][0].features,cs[1][0].targets,vocab,weights=cs[1][1]),atol=1e-6,rtol=0.)
    with pytest.raises(ValueError):ledger.revise(add=(cs[0],),expected_sha256=ledger.sha256())
