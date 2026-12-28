"""Research-only first-spike representations of actual measured native activity."""
from __future__ import annotations
import torch

def encode_spikes(spikes,onset,mode,tau=20.):
    if spikes.ndim!=2 or len(spikes)<1 or not 0<=onset<len(spikes) or not torch.isfinite(spikes).all() or not ((spikes==0)|(spikes==1)).all() or not 0<tau:raise ValueError("invalid native spike observations")
    s=spikes.bool()
    def first(start):
        z=s[start:];present=z.any(0);lat=z.to(torch.int64).argmax(0).float()
        return torch.where(present,torch.exp(-lat/tau),torch.zeros_like(lat))
    if mode=="rate":return s.float().mean(0)
    if mode=="early_rate":return s[onset:min(len(s),onset+20)].float().mean(0)
    if mode=="first_abs":return first(0)
    if mode=="first_sensor":return first(onset)
    if mode=="first_native":
        k=int(s.any(1).to(torch.int64).argmax()) if s.any() else 0
        return first(k)
    if mode=="hybrid":return torch.cat((first(onset),s.float().mean(0)))
    if mode=="rate_duplicate":return s.float().mean(0).repeat(2)
    raise ValueError("unknown spike encoding")
