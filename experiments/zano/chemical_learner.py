"""Context learning adapter; external modulators and teacher, not native Flat."""
import math
from context_discovery import Router
from chemical_routing import select, plasticity

class ChemicalLearner:
    def __init__(self, capacity):
        self.bank=Router(capacity)
        self.current=None

    def step(self, activity, ach, ne, da, energy, target=None):
        x=tuple(map(float,activity))
        n=math.hypot(*x)
        if not x or not math.isfinite(n) or n==0:
            raise ValueError("activity")
        x=tuple(v/n for v in x)
        b=self.bank
        if b.centers and len(x)!=len(b.centers[0]):
            raise ValueError("dimension")
        if target is not None and not math.isfinite(target):
            raise ValueError("target")
        lr=plasticity(da,energy)
        learn=target is not None and lr>0
        i=select([math.dist(x,c) for c in b.centers],self.current,b.capacity,ach,ne,energy,learn)
        if i is None:
            return None
        if i==len(b.centers):
            b.centers.append(x)
            b.weights.append(0.)
        prediction=b.weights[i]
        if learn:
            rate=b.rate*da*energy
            c=tuple((1-rate)*u+rate*v for u,v in zip(b.centers[i],x))
            norm=math.hypot(*c)
            b.centers[i]=tuple(v/norm for v in c)
            b.weights[i]=(1-lr)*prediction+lr*target
        self.current=i
        return prediction
