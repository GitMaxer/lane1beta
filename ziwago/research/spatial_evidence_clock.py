"""Research-only occupancy and causal repeated-channel evidence for onset."""
from __future__ import annotations
from dataclasses import dataclass,field
import torch
from .cusum_onset_clock import CUSUMOnsetClock
@dataclass
class SpatialEvidenceClock:
    mode:str
    width:int=32
    min_channels:int=4
    history:int=2
    anchors:tuple=(16,31,46)
    past:list=field(default_factory=list)
    previous:torch.Tensor|None=None
    def __post_init__(self):
        if self.mode not in ("occupancy","overlap","novel_overlap") or type(self.width) is not int or self.width<1 or type(self.min_channels) is not int or not 1<=self.min_channels<=self.width or type(self.history) is not int or not 1<=self.history<=8:raise ValueError("invalid bounded evidence clock")
        self.clock=CUSUMOnsetClock(.25,1.5,self.anchors)
    def step(self,x):
        if x.shape!=(self.width,) or not bool(torch.isfinite(x).all()) or bool((x<0).any()):raise ValueError("invalid actual raw sensor vector")
        active=x>0;n=int(active.sum());factor=min(1.,n/self.min_channels)
        if self.mode in ("overlap","novel_overlap"):
            mask=torch.stack(self.past).any(0) if self.past else torch.zeros_like(active)
            mass=float(x[mask].sum()) if self.mode=="overlap" else float((x-self.previous).abs()[mask&active].sum()) if self.previous is not None else 0.
        else:mass=float(x.sum())
        self.past.append(active.clone());self.previous=x.detach().clone()
        if len(self.past)>self.history:self.past.pop(0)
        return self.clock.step(factor*mass)
