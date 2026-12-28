import hashlib
from dataclasses import replace
import pytest
import torch
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.rehearsal_selection import centered_gradient,select_rehearsal


def fixture(name,x,target):
    h=lambda t:hashlib.sha256(t.encode()).hexdigest()
    return TrainingCapture(name,"family-"+name,"new_train",h(name),(0,1,2),h("coordinates"),
                           torch.tensor([x],dtype=torch.float32),torch.tensor([target]),1,3,0)


def test_centered_gradient_matches_autograd_and_selects_aligned():
    a=fixture("a",[1.,0.],0);b=fixture("b",[0.,1.],1);r=fixture("ref",[1.,0.],0)
    w=torch.zeros(2,3,dtype=torch.float64,requires_grad=True)
    target=torch.tensor([[2/3,-1/3,-1/3]],dtype=torch.float64)
    loss=((a.features.double()@w-target)**2).sum()/2
    loss.backward()
    assert torch.allclose(centered_gradient(a,w.detach()),w.grad)
    z=select_rehearsal([a,b],[r],w.detach(),count=1,policy="alignment")
    assert z["selected_case_ids"]==("a",)
    assert z["pool_acquisition_ticks"]==6 and z["selected_replay_positions"]==1


def test_rehearsal_rejects_leakage_and_unequal_budget():
    a=fixture("a",[1.,0.],0);b=fixture("b",[0.,1.],1);r=fixture("ref",[1.,0.],0);w=torch.zeros(2,3)
    for pool,refs in (([a,b],[a]),([a,replace(b,physical_ticks=4)],[r]),([a,b],[replace(r,family_id=a.family_id)])):
        with pytest.raises(ValueError):select_rehearsal(pool,refs,w,count=1,policy="random")
    for policy in ("random","norm","alignment","diverse"):
        q=select_rehearsal([a,b],[r],w,count=1,policy=policy)
        assert q["selected_original_ticks"]==3 and q["selected_replay_positions"]==1
