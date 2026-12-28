import torch
from ziwago.research.noisy_ca3_recurrence import noisy_recurrence,perturb
def test_noise_control_and_native_bounds():
    w=torch.zeros(4,4);cue=torch.tensor([[1.,-1.,1.,-1.]])
    assert torch.equal(noisy_recurrence(cue,w,w,w,3), (cue>0).float())
    n=torch.ones(3,1,4);q=noisy_recurrence(cue,w,w,w,3,n,.5);assert q.all()
    p=perturb(w,torch.ones_like(w),.2);assert p.diag().count_nonzero()==0 and p.max()<=1
