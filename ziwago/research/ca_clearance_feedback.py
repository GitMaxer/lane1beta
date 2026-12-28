"""Research-only bounded causal clearance proposal with ATP/drive guard."""
from __future__ import annotations
from dataclasses import dataclass
import math
@dataclass
class CalciumClearanceFeedback:
    ca_target:float=.6
    atp_floor:float=.97
    max_scale:float=4.
    gain:float=2.
    tau:float=20.
    command:float=1.
    def __post_init__(self):
        if not (0<self.ca_target<=10 and .5<=self.atp_floor<1 and 1<=self.max_scale<=8 and self.gain>0 and self.tau>0) or not all(math.isfinite(x) for x in (self.ca_target,self.atp_floor,self.max_scale,self.gain,self.tau)):raise ValueError("invalid bounded clearance parameters")
    def observe(self,ca,atp,present):
        if not math.isfinite(ca) or ca<0 or not math.isfinite(atp) or not 0<=atp<=1 or type(present) is not bool:raise ValueError("invalid actual calcium/ATP observation")
        # No elevated pump proposal at absent drive or low ATP, including
        # the following native step. Never force a firing rate target.
        if not present or atp<=self.atp_floor:self.command=1.;return self.command
        reserve=min(1.,(atp-self.atp_floor)/.02)
        target=1.+min(self.max_scale-1.,max(0.,self.gain*(ca-self.ca_target)))*reserve
        self.command+=-math.expm1(-1/self.tau)*(target-self.command)
        return self.command
