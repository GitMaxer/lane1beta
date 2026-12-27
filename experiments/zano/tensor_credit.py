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
