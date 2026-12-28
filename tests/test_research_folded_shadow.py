import torch
import hashlib
import pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.folded_shadow import FoldedShadowPlan

def test_shadow_ledger_revision_and_actual_fallback():
    l=WeightedTeacherLedger((0,1,2,3),"c"*64,2)
    def cap(key,x,y):
        c=TrainingCapture(key,key,"old_train",hashlib.sha256(key.encode()).hexdigest(),(0,1,2,3),"c"*64,torch.tensor(x,dtype=torch.float32),torch.tensor(y),len(x),len(x),0)
        w=torch.ones(len(x),dtype=torch.float64);return c,w,receipt(c,w)
    a=cap("a",[[1,0]],[1]);b=cap("b",[[0,1]],[2]);l.revise(add=(a,),expected_sha256=l.sha256())
    p=FoldedShadowPlan(l);x=torch.tensor([[1.,0.],[0.,1.]]);raw=(x@p.folded.materialize()).argmax(1).tolist()
    r=p.observe(l,x,raw);assert r[0]["certified"] and r[1]["fallback"] and not any(z["execution_permitted"] for z in r)
    with pytest.raises(RuntimeError):p.observe(l,x,[0,0])
    l.revise(add=(b,),expected_sha256=l.sha256())
    with pytest.raises(ValueError):p.observe(l,x,raw)
    q=FoldedShadowPlan(l);raw=(x@q.folded.materialize()).argmax(1).tolist()
    assert all(z["certified"] for z in q.observe(l,x,raw))
