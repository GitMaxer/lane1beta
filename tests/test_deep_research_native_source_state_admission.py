import torch
from tools.probes.deep_research.native_source_state_admission import source_state_admission,full_source_gaps

def test_admit_positive_teacher_rows_not_bad_prestate():
    pre=(("A",0,1),("A",1,9),("B",0,2));c=torch.tensor([.3,0.,-.1]);r=torch.tensor([.4,.2,.3])
    got=source_state_admission(pre,c,r,pre,torch.tensor([.02,0.,-.9]),torch.tensor([.01,.01,-.5]),eos_token=9)
    assert got["admitted"] and got["protected"]==2 and got["lost"]==0 and not got["continuous_floor_pass"]
    got=source_state_admission(pre,c,r,pre,torch.tensor([-.02,0.,1.]),torch.tensor([.01,.01,1.]),eos_token=9)
    assert not got["admitted"] and got["lost"]==1

def test_missing_event_fails_and_full_vocab_gap_is_exact():
    pre=(("A",0,1),("A",1,9));c=torch.tensor([.3,0.]);r=torch.tensor([.4,.2])
    got=source_state_admission(pre,c,r,pre[:1],c[:1],r[:1],eos_token=9)
    assert not got["admitted"] and got["missing_pre_rows"]==1
    W=torch.tensor([[3.,2.,1.],[1.,2.,5.]])
    X=torch.eye(2);y=torch.tensor([0,2]);co,ro=full_source_gaps(W,X,y,2)
    assert torch.equal(co,torch.tensor([1.,0.],dtype=torch.double))
    assert torch.equal(ro,torch.tensor([2.,3.],dtype=torch.double))
