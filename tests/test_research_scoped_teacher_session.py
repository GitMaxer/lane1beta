import torch
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import receipt
from ziwago.research.scoped_teacher_session import issuance_digest
def test_issuance_binding_changes_with_owner_anchor_row_or_weights():
    c=TrainingCapture("a","a","old_train","a"*64,(0,1,2),"b"*64,torch.tensor([[1.,0.]]),torch.tensor([1]),1,1,0);w=torch.ones(1,dtype=torch.float64);d=receipt(c,w)
    a=issuance_digest("c"*64,"d"*64,c,w,d)
    assert a!=issuance_digest("e"*64,"d"*64,c,w,d)
    assert a!=issuance_digest("c"*64,"e"*64,c,w,d)
    assert a!=issuance_digest("c"*64,"d"*64,c,w*.5,receipt(c,w*.5))
