from types import SimpleNamespace
import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.cognition.language.detail_consolidation import choose_detail_field


def test_restricted_matches_ridge_on_residual_and_survives_reload():
    x=torch.tensor([[1.,2.,3.],[2.,1.,0.],[1.,0.,1.],[0.,3.,1.]],dtype=torch.double)
    y=torch.tensor([0,1,1,0])
    anchor=torch.tensor([[0.,0.],[1.,-2.],[0.,0.]])
    eligible=torch.tensor([True,False,True])
    model=SimpleNamespace(w_projector=torch.zeros_like(anchor),last_spike_nonzero=True,
                          d_features=3,token_ids=[0,1])
    fit=LocalProjector(3,model.token_ids)
    for row,t in zip(x,y):
        model.last_features=row
        fit.observe(model,int(t))
    fit.restrict_rows(anchor,eligible)
    target=torch.nn.functional.one_hot(y,2).double()-.5-x[:,1:2]@anchor[1:2].double()
    a=x[:,eligible]
    optimum=torch.linalg.solve(a.T@a+torch.eye(2,dtype=torch.double)*fit.ridge,a.T@target)
    restored=LocalProjector.resume(model,fit.state_dict())
    anchor.zero_()
    eligible.zero_()
    fit.commit(model)
    w=model.w_projector.clone()
    assert torch.equal(w[1],torch.tensor([1.,-2.]))
    torch.testing.assert_close(w[[0,2]],optimum.float())
    model.w_projector.zero_()
    restored.commit(model)
    assert torch.equal(w,model.w_projector)
    model.token_ids.append(2)
    expanded=LocalProjector.resume(model,restored.state_dict())
    assert expanded.anchor.shape==(3,3) and not expanded.anchor[:,-1].any()


@pytest.mark.parametrize("mask",[[0,1],[False,False],[True,True],[True]])
def test_invalid_row_mask(mask):
    with pytest.raises(ValueError):
        LocalProjector(2,[1,2]).restrict_rows(torch.ones(2,2),torch.tensor(mask))


def test_invalid_anchor():
    with pytest.raises(ValueError):
        LocalProjector(2,[1,2]).restrict_rows(torch.ones(3,2),torch.tensor([True,False]))


def test_word_channel_learned_from_events_and_fails_closed_on_ambiguity():
    labels=torch.tensor([1,1,2,2])
    x=torch.ones(4,3,64)
    x[2:,2].neg_()
    best,scores=choose_detail_field(x,labels)
    assert best==2 and scores.tolist()==[0,0,2]
    assert choose_detail_field(x.flip(1),labels)[0]==0
    x[:,1]=x[:,2]
    with pytest.raises(ValueError):
        choose_detail_field(x,labels)
    with pytest.raises(ValueError):
        choose_detail_field(x[:-1],labels[:-1])
