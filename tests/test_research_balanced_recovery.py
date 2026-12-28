import torch,pytest
from ziwago.research.balanced_recovery import mix_teacher_eos
from ziwago.research.native_continual import TrainingCapture
def test_independent_observed_eos_mixture():
    v=(1,2,9);a=TrainingCapture("c","f","new_train","1"*64,v,"3"*64,torch.tensor([[1.,0.],[0.,1.]]),torch.tensor([2,9]),2,4,0)
    b=TrainingCapture("c","f","new_train","2"*64,v,"3"*64,torch.tensor([[2.,0.],[3.,1.]]),torch.tensor([2,2]),2,4,0)
    r={"kept":[0,1],"off_prefix":[1]};x=mix_teacher_eos(a,b,r,2,9,"off")
    assert torch.equal(x.features,torch.stack((b.features[1],a.features[1]))) and x.targets.tolist()==[2,9]
    with pytest.raises(ValueError):mix_teacher_eos(a,a,r,2,9,"off")
