"""Research-only causal raw-sensor mass qualification before gain normalization."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .causal_anchor_clock import AnchorClock
@dataclass
class MassQualifiedOnset:
    floor:float=.25
    confirm_steps:int=3
    anchors:tuple=(16,31,46)
    def __post_init__(self):
        if not math.isfinite(self.floor) or self.floor<=0:raise ValueError("invalid raw mass floor")
        self.clock=AnchorClock("confirmed_onset",self.anchors,confirm_steps=self.confirm_steps)
    def step(self,raw_mass):
        if not math.isfinite(raw_mass) or raw_mass<0:raise ValueError("invalid observed raw sensor mass")
        return self.clock.step(raw_mass>=self.floor)
