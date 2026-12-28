"""Research-only one-sided cumulative-evidence onset clock (no backdating)."""
from __future__ import annotations
from dataclasses import dataclass
import math
@dataclass
class CUSUMOnsetClock:
    drift:float=.25
    threshold:float=1.5
    anchors:tuple=(16,31,46)
    ticks:int=0
    evidence:float=0.
    onset:int|None=None
    def __post_init__(self):
        if not math.isfinite(self.drift) or not math.isfinite(self.threshold) or self.drift<0 or self.threshold<=0 or not self.anchors or tuple(sorted(set(self.anchors)))!=self.anchors or any(type(v) is not int or v<1 for v in self.anchors):raise ValueError("invalid bounded onset detector")
    def step(self,raw_mass):
        if not math.isfinite(raw_mass) or raw_mass<0:raise ValueError("invalid observed raw mass")
        tick=self.ticks;self.ticks+=1
        if self.onset is None:
            self.evidence=max(0.,self.evidence+raw_mass-self.drift)
            if self.evidence>=self.threshold:self.onset=tick
        if self.onset is None:return None
        delta=tick-self.onset
        return self.anchors.index(delta) if delta in self.anchors else None
