import pytest
import torch

from ziwago.cognition.language.external_readout_methods import fit_adam, fit_ridge, _SourceTeacherKL
from test_external_readout import make_loop, inputs


@pytest.mark.parametrize("temperature",[.5,2.,5.])
def test_centered_teacher_kl_gradient_matches_dense(temperature):
    torch.manual_seed(12)
    student=torch.randn(5,7,requires_grad=True);teacher=torch.randn(5,7)
    expected=temperature**2*torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student/temperature,dim=-1),
        torch.nn.functional.softmax(teacher/temperature,dim=-1),reduction="batchmean")
    grad=torch.autograd.grad(expected,student)[0]
    actual=_SourceTeacherKL.apply(student,teacher,temperature)
    new=torch.autograd.grad(actual,student)[0]
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
    torch.testing.assert_close(new,grad,rtol=3e-6,atol=2e-7)


def test_actual_native_readout_self_distill_large_offset_stays_fixed():
    loop=make_loop()
    loop.w_projector.zero_();loop.w_projector[0,:]=1.
    x=torch.zeros(1,loop.d_features);x[:,0]=1e38
    y=torch.tensor([12]);valid=torch.tensor([True])
    before=loop.w_projector.clone()
    result=fit_adam(loop,x,y,valid,epochs=1,distill=1.,temperature=.1,
                    norm_corridor=None,anchor_strength=0.)
    assert result.report["epoch_objectives_at_step_weights"]==[0.]
    assert torch.equal(result.weights,before)
    assert torch.equal(loop.w_projector,before)


def test_adam_rejects_nonfinite_second_moment_not_silent_noop():
    loop=make_loop()
    loop.w_projector.zero_();loop.w_projector[0,:]=1.
    x=torch.zeros(1,loop.d_features);x[:,0]=1e22
    with pytest.raises(ValueError,match="second moment"):
        fit_adam(loop,x,torch.tensor([12]),torch.tensor([True]),epochs=1,distill=0.,
                 norm_corridor=None,anchor_strength=0.)


@pytest.mark.parametrize("method",[fit_adam,fit_ridge])
def test_external_projection_under_caller_amp_is_fp32(method):
    loop=make_loop();axis=torch.zeros(loop.d_features);axis[:2]=torch.tensor([.6,.8]);loop.set_decoder_axis(axis)
    x,y,valid=inputs(loop)
    kwargs=dict(norm_corridor=None)
    if method==fit_adam:kwargs.update(epochs=2)
    original=loop.w_projector.clone()
    a=method(loop,x,y,valid,**kwargs)
    with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
        b=method(loop,x,y,valid,**kwargs)
    assert torch.equal(a.weights,b.weights)
    assert torch.equal(loop.w_projector,original)
