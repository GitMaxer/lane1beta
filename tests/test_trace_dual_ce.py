import pytest
import torch
import torch.nn.functional as F
from ziwago.cognition.language.trace_dual_ce import dual_temperature_ce,mixed_role_geometry_loss
from ziwago.cognition.language.trace_role_geometry import role_geometry_loss

@pytest.mark.parametrize('chunk',[1,7,128])
@pytest.mark.parametrize('scale,raw_weight',[(8.,.25),(1.,.5),(.5,0.),(3.,1.)])
def test_dual_objective_matches_dense_gradients(chunk,scale,raw_weight):
    g=torch.Generator().manual_seed(7);x=torch.randn(11,17,generator=g,dtype=torch.float64,requires_grad=True)
    w=torch.randn(17,29,generator=g,dtype=torch.float64,requires_grad=True);y=torch.arange(11)%29
    dense=raw_weight*F.cross_entropy(x@w,y)+(1-raw_weight)*F.cross_entropy(scale*(x@w),y)
    grads=torch.autograd.grad(dense,(x,w));loss=dual_temperature_ce(x,w,y,scale=scale,raw_weight=raw_weight,chunk=chunk)
    new=torch.autograd.grad(loss,(x,w));torch.testing.assert_close(loss,dense,atol=1e-12,rtol=1e-12)
    for a,b in zip(grads,new):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

def test_mixed_role_matches_previous_two_pass_loss_and_gradients():
    torch.manual_seed(9);x=torch.randn(2,7,14,requires_grad=True);w=torch.randn(14,32,requires_grad=True)
    y=torch.randint(0,32,(2,7));f=(y[...,None]+1)%32;valid=torch.rand(2,7)>.1;event=torch.rand(2,7)>.3;mask=torch.ones_like(f,dtype=torch.bool)
    kwargs=dict(valid=valid,eventful=event,foils=f,foil_mask=mask,margin=.1,margin_weight=.3,chunk=7)
    ref=.75*role_geometry_loss(x,w,y,scale=8.,**kwargs)+.25*role_geometry_loss(x,w,y,scale=1.,**kwargs)
    a=torch.autograd.grad(ref,(x,w));new=mixed_role_geometry_loss(x,w,y,scale=8.,raw_weight=.25,**kwargs);b=torch.autograd.grad(new,(x,w))
    torch.testing.assert_close(ref,new,rtol=1e-6,atol=1e-6)
    for l,r in zip(a,b):torch.testing.assert_close(l,r,rtol=2e-5,atol=1e-6)

def test_bad_cases():
    x=torch.zeros(1,2);w=torch.ones(2,3)
    with pytest.raises(ValueError):dual_temperature_ce(x,w,torch.tensor([3]),scale=2.,raw_weight=.5)
    with pytest.raises(ValueError):dual_temperature_ce(x,w,torch.tensor([0]),scale=-1.,raw_weight=.5)
