"""Experimental shadow recurrence with fast activity noise and slow weight perturbation."""
from __future__ import annotations
import torch

def noisy_recurrence(cue,auto,assoc,seq,steps,noise=None,sigma=0.,cue_gain=.1):
    if cue.ndim!=2 or auto.ndim!=2 or auto.shape!=assoc.shape or auto.shape!=seq.shape or auto.shape!=(cue.shape[1],cue.shape[1]) or steps<2 or not 0<=sigma<=1:raise ValueError("invalid native recurrence")
    if any(not torch.isfinite(v).all() for v in (cue,auto,assoc,seq)) or (sigma and (noise is None or noise.shape!=(steps,*cue.shape) or not torch.isfinite(noise).all())):raise ValueError("invalid noise observations")
    a=cue.clone();d=cue@assoc.T
    for t in range(steps):
        rec=a@auto.T;s=a@seq.T;drive=2.*rec+.35*s+2.*d+cue_gain*cue
        if sigma:drive=drive+sigma*noise[t]
        a=torch.tanh(drive)
    return (a>0).float()

def perturb(w,noise,sigma):
    if w.shape!=noise.shape or w.ndim!=2 or w.shape[0]!=w.shape[1] or not torch.isfinite(w).all() or not torch.isfinite(noise).all() or not 0<=sigma<=1:raise ValueError("invalid slow perturbation")
    p=(w+sigma*noise).clamp(-1,1);p.fill_diagonal_(0.)
    return p
