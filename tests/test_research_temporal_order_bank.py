import pytest
import torch
from ziwago.memory.dual_hippocampus import MergedLaplaceBank
from ziwago.research.temporal_order_bank import TemporalOrderBank,fit_readout,predict_readout


def test_antisymmetric_trace_order_swap_and_equal_native_state_bytes():
    native=MergedLaplaceBank(8);native.reset_state()
    a=torch.zeros(1,8);a[0,0]=1;b=torch.zeros(1,8);b[0,1]=1
    x=TemporalOrderBank(8,native.alphas);y=TemporalOrderBank(8,native.alphas);s=TemporalOrderBank(8,native.alphas,symmetric=True)
    for event in (a,b):x.step(event);native.step(event);s.step(event)
    for event in (b,a):y.step(event)
    assert torch.equal(x.state[6],-y.state[6]) and bool(x.state[6].norm())
    assert torch.equal(x.state[[0,1,2,3,4,5,7]],native.state[[0,1,2,3,4,5,7]])
    assert x.tensor_bytes()==native.state.numel()*4+native.alphas.numel()*4
    assert torch.equal(s.state[6].abs(),x.state[6].abs())
    before=x.state.clone()
    with pytest.raises(ValueError):x.step(torch.full((1,8),float('nan')))
    assert torch.equal(x.state,before)


def test_train_only_ridge_fit_finite():
    x=torch.eye(4);y=torch.tensor([[-1.],[1.],[-1.],[1.]])
    pred=predict_readout(fit_readout(x,y),x)
    assert torch.equal(pred.sign(),y)
