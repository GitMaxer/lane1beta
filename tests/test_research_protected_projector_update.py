import torch
from ziwago.research.protected_projector_update import propose
def test_exact_protected_slot_on_independent_new_feature():
    old=torch.tensor([[1.,-1.],[0.,0.],[0.,0.]])
    x=torch.tensor([[1.,0.,0.]]);z=torch.tensor([[1.,1.,0.]])
    w,r=propose(old,x,z,torch.tensor([2]),(1,2),.001)
    assert torch.equal(x@old,x@w) and (z@w).argmax()==1 and r["protected_argmax_equal"]==1
