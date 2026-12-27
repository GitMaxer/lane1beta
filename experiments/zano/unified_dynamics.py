"""Experimental fixed-topology composition, not native Flat.
One tick = 1 ms. Chemistry and energy are normalized model quantities.
"""
import math
from graph_chemistry import canonical_groups,_schedule,_diffuse_validated,occupancy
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
        self._diffusion_schedule=_schedule(canonical_groups(n,self.edges))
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
        transport=self.transport.fork()
        for _,post,value in transport.advance(transport.now+1):
            incoming[post]+=value
        if not all(map(math.isfinite,incoming)):
            raise ValueError("delivery overflow")
        field=_diffuse_validated([.99*c+.01*x for c,x in zip(self.field,self.x)],self._diffusion_schedule,1)
        bound=[occupancy(r,c,.3,.2,1) for r,c in zip(self.bound,field)]
        available=[receptor_availability(a,r,.1,.01,1) for a,r in zip(self.available,bound)]
        gain=[1+r*a if self.chemistry else 1. for r,a in zip(bound,available)]
        x,energy=step(self.x,self.energy if self.metabolism else [1.]*n,self.zero,[u*g for u,g in zip(incoming,gain)],1,cost=.02 if self.metabolism else 0.)
        memory=[memory_step(m,v,(5.,50.,500.),1) for m,v in zip(self.memory,x)]
        for post,row in enumerate(self.weights):
            for pre,w in enumerate(row):
                if w and x[pre]:
                    transport.emit(Link(post,self.delays[post][pre],w),x[pre])
        if not all(math.isfinite(v) and 0<=v<=1+1e-15 for v in (*x,*energy,*field,*bound,*available,*(v for m in memory for v in m))):
            raise ValueError("unphysical candidate")
        self.x,self.energy,self.field,self.bound,self.available,self.memory=x,energy,field,bound,available,memory
        self.transport=transport
        return tuple(self.x)
