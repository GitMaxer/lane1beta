"""Deterministic fixed-point FPE emission on nonnegative integer physical ticks."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True,slots=True,init=False)
class TickPhase:
    fine:int
    q:int
    rate:np.ndarray
    origin:np.ndarray
    def __init__(self,frequency_cycles,origin_cycles,fine=24,q=8):
        if type(fine)is not int or not 4<=fine<=32 or type(q)is not int or q not in(4,8,16,32,64,128,256)or q>2**fine:raise ValueError('phase geometry')
        f=np.asarray(frequency_cycles,dtype=np.float64);o=np.asarray(origin_cycles,dtype=np.float64)
        if f.ndim!=1 or o.shape!=f.shape or not len(f)or not np.all(np.isfinite(f))or not np.all(np.isfinite(o))or np.any(np.abs(f)>1e6)or np.any(np.abs(o)>1e6):raise ValueError('finite frequency and origin')
        scale=1<<fine;dtype=np.uint16 if fine<=16 else np.uint32
        def encode(a):return (np.rint(np.remainder(a,1.)*scale).astype(np.uint64)&np.uint64(scale-1)).astype(dtype)
        r,z=encode(f),encode(o);r.flags.writeable=False;z.flags.writeable=False
        for k,v in (('fine',fine),('q',q),('rate',r),('origin',z)):object.__setattr__(self,k,v)
    def phase_fine(self,tick):
        if type(tick)is not int or tick<0:raise ValueError('integer nonnegative physical tick')
        mask=(1<<self.fine)-1;return ((self.rate.astype(np.uint64)*np.uint64(tick&mask)+self.origin.astype(np.uint64))&np.uint64(mask))
    def advance_fine(self,state,delta):
        if type(delta)is not int or delta<0 or not isinstance(state,np.ndarray)or state.shape!=self.rate.shape or state.dtype!=np.uint64 or np.any(state>=1<<self.fine):raise ValueError('integer phase advance')
        mask=(1<<self.fine)-1;return (state+self.rate.astype(np.uint64)*np.uint64(delta&mask))&np.uint64(mask)
    def emit(self,tick):
        shift=self.fine-(self.q.bit_length()-1);z=self.phase_fine(tick)
        if shift:z=(z+np.uint64(1<<(shift-1)))>>np.uint64(shift)
        return (z&np.uint64(self.q-1)).astype(np.uint8)
    @property
    def logical_bytes(self):return self.rate.nbytes+self.origin.nbytes

def similarity(a,b,q):
    if a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8 or np.any(a>=q)or np.any(b>=q):raise ValueError('phase emission code')
    return float(np.cos(2*np.pi*(a.astype(np.int16)-b.astype(np.int16))/q).mean())
