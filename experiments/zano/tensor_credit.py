import torch

@torch.no_grad()
def credit(weight, anchor, importance, fast, slow, pre, error, modulator, energy, dt=1., lr=.01):
    """Per-edge tensors; pre is activity at the actual delivery delay."""
    target=pre*error
    a=-torch.expm1(weight.new_tensor(-dt/20.))
    b=-torch.expm1(weight.new_tensor(-dt/500.))
    fast=torch.lerp(fast,target,a)
    slow=torch.lerp(slow,target,b)
    delta=lr*dt*energy*(modulator*(.8*fast+.2*slow)-importance*(weight-anchor))
    return (weight+delta).clamp(-1,1),fast,slow

# Legacy credit() is the coincident-error baseline. These functions implement
# separate local acquisition and delayed external modulation.
import math

def _validate(tensors):
    first=tensors[0]
    if first.dtype not in (torch.float32,torch.float64) or any(t.shape!=first.shape or t.device!=first.device or t.dtype!=first.dtype for t in tensors):
        raise ValueError("edge geometry")
    if not bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all()):
        raise ValueError("nonfinite eligibility")

@torch.no_grad()
def observe(fast,slow,pre,post_activity,dt=1.):
    """Local event-only acquisition; no weight or teacher inputs."""
    _validate((fast,slow,pre,post_activity))
    if not math.isfinite(dt) or dt<0 or not bool(torch.stack([((v>=0)&(v<=1)).all() for v in (pre,post_activity,fast,slow)]).all()):
        raise ValueError("invalid event eligibility")
    target=pre*post_activity
    a=-torch.expm1(fast.new_tensor(-dt/20.))
    b=-torch.expm1(slow.new_tensor(-dt/500.))
    return torch.lerp(fast,target,a),torch.lerp(slow,target,b)

@torch.no_grad()
def apply_credit(weight,anchor,importance,fast,slow,error,modulator,energy,dt=1.,lr=.01,protection=1.):
    """Consume existing trace without aging; no in-place writes or broadcast."""
    _validate((weight,anchor,importance,fast,slow,error,modulator,energy))
    valid=((weight.abs()<=1)&(anchor.abs()<=1)&(importance>=0)&(error.abs()<=1)&(modulator.abs()<=1)&(energy>=0)&(energy<=1)&(fast>=0)&(fast<=1)&(slow>=0)&(slow<=1))
    if not all(math.isfinite(v) and v>=0 for v in (dt,lr,protection)) or not bool(valid.all()):
        raise ValueError("invalid delayed credit")
    delta=lr*dt*energy*(error*modulator*(.8*fast+.2*slow)-protection*importance*(weight-anchor))
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("credit overflow")
    return (weight+delta).clamp(-1,1)

@torch.no_grad()
def step_delayed(weight,anchor,importance,fast,slow,pre,post_activity,error,modulator,energy,dt=1.,lr=.01,protection=1.):
    fast,slow=observe(fast,slow,pre,post_activity,dt)
    return apply_credit(weight,anchor,importance,fast,slow,error,modulator,energy,dt,lr,protection),fast,slow
