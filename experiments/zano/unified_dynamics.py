"""Experimental fixed-topology composition, not native Flat.
One tick = 1 ms. Chemistry and energy are normalized model quantities.
"""
import math
from graph_chemistry import diffuse, occupancy
from adaptive_dynamics import receptor_availability, memory_step
from metabolic_wiring import step
from temporal_connectome import Link, Transport

class Engine:
    def __init__(self, weights, delays, diffusion_edges, chemistry=True, metabolism=True):
        self.n=len(weights)
        n=self.n
        if not n or len(delays)!=n or any(len(row)!=n for row in (*weights,*delays)):
            raise ValueError("geometry")
        if any(not math.isfinite(w) for row in weights for w in row) or any(type(d) is not int or d<1 for row in delays for d in row):
            raise ValueError("invalid links")
        self.weights=tuple(tuple(row) for row in weights)
        self.delays=tuple(tuple(row) for row in delays)
        self.edges=tuple(diffusion_edges)
        diffuse([0.]*n,self.edges,0)
        self.chemistry=chemistry
        self.metabolism=metabolism
        self.x=[0.]*n
        self.energy=[1.]*n
        self.field=[0.]*n
        self.bound=[0.]*n
        self.available=[1.]*n
        self.memory=[(0.,0.,0.) for _ in range(n)]
        self.transport=Transport()
        self.zero=[[0.]*n for _ in range(n)]

    def tick(self, drive):
        if len(drive)!=self.n or any(not math.isfinite(v) for v in drive):
            raise ValueError("invalid drive")
        n=self.n
        incoming=list(drive)
        for _,post,value in self.transport.advance(self.transport.now+1):
            incoming[post]+=value
        self.field=diffuse([.99*c+.01*x for c,x in zip(self.field,self.x)],self.edges,1)
        self.bound=[occupancy(r,c,.3,.2,1) for r,c in zip(self.bound,self.field)]
        self.available=[receptor_availability(a,r,.1,.01,1) for a,r in zip(self.available,self.bound)]
        gain=[1+r*a if self.chemistry else 1. for r,a in zip(self.bound,self.available)]
        self.x,self.energy=step(self.x,self.energy if self.metabolism else [1.]*n,self.zero,[u*g for u,g in zip(incoming,gain)],1,cost=.02 if self.metabolism else 0.)
        self.memory=[memory_step(m,x,(5.,50.,500.),1) for m,x in zip(self.memory,self.x)]
        for post,row in enumerate(self.weights):
            for pre,w in enumerate(row):
                if w and self.x[pre]:
                    self.transport.emit(Link(post,self.delays[post][pre],w),self.x[pre])
        return tuple(self.x)
