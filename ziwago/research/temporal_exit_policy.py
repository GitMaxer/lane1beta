"""Research-only causal prefix-class convergence guard."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class TemporalExitPolicy:
    stable:int
    margin:float
    drift:float
    def admit(self,history):
        if type(self.stable) is not int or self.stable<2 or not math.isfinite(self.margin) or self.margin<0 or not math.isfinite(self.drift) or self.drift<0:raise ValueError("invalid temporal exit policy")
        if len(history)<self.stable:return False
        seq=history[-self.stable:]
        return (all(r["winner"]==seq[-1]["winner"] for r in seq)
                and all(r["margin"]>=self.margin for r in seq)
                and max(abs(r["margin"]-seq[-1]["margin"]) for r in seq)<=self.drift)
def select(policy,rows):
    for i in range(len(rows)-1):
        if policy.admit(rows[:i+1]):return i
    return len(rows)-1
