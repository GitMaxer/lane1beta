"""Passive exact physical frame observer for a detached native cortical owner."""
import weakref
import numpy as np
from native_dht_window import require
from transactional_retention import exec_id
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE,ZoneEventFrame,MeshChemicalSnapshot
from legendre_context import matrices
from affine_legendre_context import steady

class PassiveSlowContext:
    def __init__(self,owner,order=8,window=32):
        require(type(owner)is SparselyGatedCorticalMoE and type(owner.global_clock_tick)is int
                and owner.n_columns<=4,'bounded exact detached cortical owner')
        self.owner=owner;self._ref=weakref.ref(owner);self.execution=exec_id()
        self.a,self.b=matrices(order,window);self.state=None
        self.last=owner.global_clock_tick;self.samples=0;self.order=order;self.window=window;self.closed=False
    def _check(self):
        require(not self.closed and self.execution==exec_id() and self.owner is self._ref(),
                'current exclusive passive owner')
    def step(self,x,*,organism_context,**kwargs):
        self._check();h=self.owner
        tick=organism_context.get('tick')
        require(type(tick)is int and h.global_clock_tick==self.last and tick==self.last+1,
                'exact contiguous observed tick; no gap filling')
        out=h.step(x,organism_context=organism_context,**kwargs)
        try:
            frames=out.zone_event_frames
            require(len(frames)==1 and h.global_clock_tick==tick,'one actual current native frame')
            f=frames[0]
            require(type(f)is ZoneEventFrame and f.tick_id==tick and type(f.chemistry)is MeshChemicalSnapshot,
                    'actual clocked chemical source frame')
            s=f.chemistry.plasticity_at(tick)
            x=np.array([s.nmda_gain,s.da_phasic],np.float64)
            if self.state is None:self.state=steady(self.a,self.b)[:,None]*x[None,:]
            self.state=self.a@self.state+self.b[:,None]*x[None,:]
            self.samples+=1;self.last=tick
        except BaseException:
            self.closed=True
            raise
        return out
    def read(self,lag):
        self._check()
        require(type(lag)is int and 0<=lag<min(self.window,self.samples)
                and self.owner.global_clock_tick==self.last,'actual observed bounded history only')
        from numpy.polynomial.legendre import legvander
        w=legvander(2*(lag+.5)/self.window-1,self.order-1).reshape(self.order)
        return w@self.state
    def close(self):self.closed=True
