"""Research-only anchor selection using prefix-observable clocks."""
from __future__ import annotations
from dataclasses import dataclass
@dataclass
class AnchorClock:
    mode:str
    anchors:tuple=(20,37,54)
    ticks:int=0
    events:int=0
    onset:int|None=None
    def __post_init__(self):
        if self.mode not in ("physical","onset","event") or not self.anchors or tuple(sorted(set(self.anchors)))!=self.anchors or any(type(v) is not int or v<1 for v in self.anchors):raise ValueError("invalid causal anchor clock")
    def step(self,nonempty):
        if type(nonempty) is not bool:raise ValueError("explicit event observation required")
        p=self.ticks;self.ticks+=1
        if nonempty:
            if self.onset is None:self.onset=p
            self.events+=1
        if self.mode=="physical":r=p
        elif self.mode=="onset":r=None if self.onset is None else p-self.onset
        else:r=self.events if nonempty else None
        return self.anchors.index(r) if r in self.anchors else None
