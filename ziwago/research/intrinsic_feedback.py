"""Bounded causal population-rate control, research-only output proposal."""
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass
class IntrinsicFeedback:
    target:float
    limit:float
    tau_rate:float=50.
    tau_presence:float=10.
    gain:float=1.
    gated:bool=True
    estimate:float=0.
    presence:float=0.
    command:float=0.
    def __post_init__(self):
        if not (0<self.target<=1 and 0<self.limit<=20 and self.tau_rate>0 and self.tau_presence>0 and self.gain>0) or not all(math.isfinite(x) for x in (self.target,self.limit,self.tau_rate,self.tau_presence,self.gain)):
            raise ValueError("invalid bounded controller")
    def observe(self,spike_rate,drive_present):
        if not math.isfinite(spike_rate) or not 0<=spike_rate<=1 or type(drive_present) is not bool:raise ValueError("invalid native observation")
        self.estimate+=-math.expm1(-1/self.tau_rate)*(spike_rate-self.estimate)
        self.presence+=-math.expm1(-1/self.tau_presence)*(float(drive_present)-self.presence)
        if self.gated and self.presence<.05:
            # Remove excitation proposal after observed silence, no target enforcement.
            self.command*=math.exp(-1/self.tau_presence)
        else:
            proposed=self.command+self.gain*(self.target-self.estimate)
            self.command=max(0.,min(self.limit,proposed))
        return self.command
