import torch
from ziwago.research.resource_model_selection import bounded_step,select_expansion
def test_bounded_model_and_frozen_validation():
    q=torch.ones(3);lo=q*.5;hi=q*1.5;out,r=bounded_step(q,torch.eye(3),torch.tensor([5.,-5.,0.]),lo,hi)
    assert out.tolist()==[.5,1.5,1.] and r["at_bound"]==2
    assert select_expansion(1e-3,1e-5)=="expanded" and select_expansion(1e-9,1e-12)=="base"
