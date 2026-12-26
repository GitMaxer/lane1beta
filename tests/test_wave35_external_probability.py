"""Wave35 actual external objective and native decoder transform fixtures."""
import math
import pytest
import torch

from ziwago.cognition.language.trace_dual_ce import dual_temperature_ce, mixed_role_geometry_loss
from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics, role_geometry_loss
from ziwago.cognition.language.external_readout import fit_external_readout
from test_external_readout import make_loop


@pytest.mark.parametrize("dtype,offset",[(torch.float32,1e20),(torch.float64,1e200)])
@pytest.mark.parametrize("raw", [0.,.5,1.])
@pytest.mark.parametrize("chunk", [1,2,4])
def test_dual_common_offset_correct_nll_and_gradient(dtype,offset,raw,chunk):
    x=torch.ones(1,1,dtype=dtype,requires_grad=True)
    w=torch.full((1,3),offset,dtype=dtype,requires_grad=True)
    scale=3.
    result=dual_temperature_ce(x,w,torch.tensor([1]),scale=scale,raw_weight=raw,chunk=chunk)
    result.backward()
    expected=torch.tensor([[1/3.,-2/3.,1/3.]],dtype=dtype)*(raw+(1-raw)*scale)
    assert float(result.detach())==pytest.approx(math.log(3))
    torch.testing.assert_close(w.grad,expected)


def test_temperature_centering_before_absolute_overflow_and_unused_branch():
    x=torch.ones(1,1)
    w=torch.full((1,3),1e38)
    target=torch.tensor([1])
    assert float(dual_temperature_ce(x,w,target,scale=8.,raw_weight=.5,chunk=2))==pytest.approx(math.log(3))
    assert float(dual_temperature_ce(x,w,target,scale=1e200,raw_weight=1.,chunk=2))==pytest.approx(math.log(3))
    assert raw_scaled_metrics(x,w,target,scale=8.,chunk=2)["mean_scaled_nll"]==pytest.approx(math.log(3))
    assert float(role_geometry_loss(x,w,target,scale=8.,chunk=2))==pytest.approx(math.log(3))


def test_scaled_only_shrinks_extreme_opposite_logits():
    x=torch.ones(1,1)
    w=torch.tensor([[-3e38,3e38]])
    # Raw contrast overflows but scaled contrast finite and small.
    loss=dual_temperature_ce(x,w,torch.tensor([0]),scale=2e-38,raw_weight=0.,chunk=1)
    assert float(loss)==pytest.approx(float(torch.nn.functional.softplus(torch.tensor(12.))),rel=1e-6)


def test_common_offset_role_margin_not_erased():
    x=torch.ones(1,1,requires_grad=True)
    w=torch.full((1,3),1e20,requires_grad=True)
    y=torch.tensor([1]);foils=torch.tensor([[0]])
    kwargs=dict(valid=torch.tensor([True]),eventful=torch.tensor([True]),foils=foils,
                foil_mask=torch.ones_like(foils,dtype=torch.bool),margin=.25,margin_weight=1.,chunk=2)
    assert float(role_geometry_loss(x,w,y,scale=1.,**kwargs))==pytest.approx(math.log(3)+.25)
    assert float(mixed_role_geometry_loss(x,w,y,scale=3.,raw_weight=.5,**kwargs))==pytest.approx(math.log(3)+.25)


def test_external_readout_native_axis_fp32_and_common_offset():
    loop=make_loop()
    loop.w_projector.zero_();loop.w_projector[0,:]=1.
    axis=torch.zeros(loop.d_features);axis[1]=1.
    loop.set_decoder_axis(axis)
    x=torch.zeros(1,loop.d_features);x[:,0]=1e20
    y=torch.tensor([12]);valid=torch.tensor([True])
    original=loop.w_projector.clone()
    result=fit_external_readout(loop,x,y,valid,learning_rate=1e-20)
    with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
        amp=fit_external_readout(loop,x,y,valid,learning_rate=1e-20)
    assert result.report["epoch_nll_at_step_weights"]==pytest.approx([math.log(3)])
    torch.testing.assert_close(result.weights[0],torch.tensor([2/3,5/3,2/3]))
    assert torch.equal(result.weights,amp.weights)
    assert torch.equal(loop.w_projector,original)
