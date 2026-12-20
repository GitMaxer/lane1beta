"""Bounded sketch for candidate admission. Estimates are ranking signals, not proof.
Counts use only sampled, chemically qualified, causal events; periodic decay
allows old statistics to lose influence. No target labels or host action feedback.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(eq=False)
class SelectionStats:
    source: np.ndarray
    target: np.ndarray
    sketch: np.ndarray
    ticks: float = 0.
    updates: int = 0

    def __eq__(self,other):
        return isinstance(other,SelectionStats) and self.ticks==other.ticks and self.updates==other.updates and all(np.array_equal(getattr(self,k),getattr(other,k)) for k in ("source","target","sketch"))

    @classmethod
    def create(cls, width, bins):
        return cls(np.zeros(width), np.zeros(width), np.zeros((3,bins)))

    def indices(self, pair):
        x,y=pair; n=self.sketch.shape[1]
        # Fixed independent-ish hash mixes; Python hash randomization is irrelevant.
        return tuple(((x*a+y*b+(x+1)*(y+1)*c) & 0xffffffff)%n
                     for a,b,c in ((73856093,19349663,83492791),(2654435761,2246822519,3266489917),(1597334677,3812015801,95828211)))

    def observe(self, past, current, pairs):
        self.updates+=1
        if self.updates%128==0:
            self.source*=.5;self.target*=.5;self.sketch*=.5;self.ticks*=.5
        self.ticks+=1
        for x in past:self.source[x]+=1
        for y in current:self.target[y]+=1
        for k in pairs:
            for i,j in enumerate(self.indices(k)):self.sketch[i,j]+=1

    def estimate(self,k):
        x,y=k
        return min(self.source[x],self.target[y],min(self.sketch[i,j] for i,j in enumerate(self.indices(k))))

    def lift(self,k):
        x,y=k; joint=self.estimate(k)
        return joint/(self.source[x]+4.)-self.target[y]/(self.ticks+4.)

    def priority(self,k,mode):
        n=self.estimate(k)
        return n if mode=='repeat' else float(np.sqrt(n))*max(0.,self.lift(k))
