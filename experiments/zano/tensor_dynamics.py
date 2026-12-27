"""Experimental PyTorch kernels, not native Flat.

Trusted-input hot path: callers validate finite FP32/64 tensors, matching
device/dtype, positive tau, nonnegative rates and dt before execution.
No host synchronization or in-place state mutation inside these kernels.
"""
import torch

def relax(state, target, tau, dt):
    a=-torch.expm1(-dt/tau)
    return torch.lerp(state,target,a)

def receptor(bound, concentration, kon, koff, dt):
    on=kon*concentration
    rate=on+koff
    safe=torch.where(rate>0,rate,torch.ones_like(rate))
    return torch.lerp(bound,on/safe,-torch.expm1(-dt*rate))

def availability(state, occupied, desensitize, recover, dt):
    rate=recover+desensitize*occupied
    safe=torch.where(rate>0,rate,torch.ones_like(rate))
    return torch.lerp(state,recover/safe,-torch.expm1(-dt*rate))

def metabolic_step(x, energy, weights, drive, dt, tau, recovery, cost):
    """x/energy/drive [B,N], weights [post,pre]; scalar tensor rates."""
    target=energy*torch.tanh(drive+x@weights.T).clamp_min(0)
    rate=recovery+cost*x
    safe=torch.where(rate>0,rate,torch.ones_like(rate))
    return relax(x,target,tau,dt),torch.lerp(energy,recovery/safe,-torch.expm1(-dt*rate))

def traces(state, drive, taus, dt):
    """state [B,N,K], drive [B,N], taus [K]."""
    return relax(state,drive.unsqueeze(-1).expand_as(state),taus,dt)
