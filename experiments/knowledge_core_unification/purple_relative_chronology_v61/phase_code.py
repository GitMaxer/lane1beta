"""Detached relative-time binding on exact observed 64D physical inputs.

Inspired by FHRR shift-equivariant positional binding (Rachkovskij & Kleyko
2022 arXiv:2201.11691), but using actual real-amplitude pole/physical vectors
and deterministic frequencies; not a new inference route, nor paper replica.
"""
from __future__ import annotations
import numpy as np
from relative_path import require
def phase_key(dim):
    require(type(dim)is int and 1<=dim<=4096,'bounded phase coordinates')
    return 2*np.pi*np.arange(1,dim+1,dtype=np.float64)/(2*dim+1)
def code(vectors,times):
    x=np.asarray(vectors,dtype=np.float64);t=np.asarray(times)
    require(x.ndim==2 and 1<=len(x)<=32 and t.shape==(len(x),)and t.dtype.kind in'iu'and np.isfinite(x).all(),'exact bounded inputs and integer positions')
    return np.mean(x*np.exp(1j*t[:,None]*phase_key(x.shape[1])[None,:]),axis=0)
def bundle(frames,vectors,boundary):
    x=np.asarray(vectors,dtype=np.float64);require(x.ndim==2 and len(x)==len(frames)and len(frames)>=3,'matched actual frame/input inventory')
    require([f.tick for f in frames]==list(range(boundary+1,boundary+len(frames)+1)),'observed boundary')
    source=[i for i,f in enumerate(frames)if f.kind=='source'];event=[i for i,f in enumerate(frames)if f.kind!='zero_control'];ticks=np.array([f.tick for f in frames],dtype=np.int64)
    require(source and frames[-1].kind=='motor','actual derived motor anchor')
    return {
        # Same vector dimension and complex coordinate budget for all arms.
        'bag':code(x[event],np.zeros(len(event),dtype=np.int64)),
        'event_rank':code(x[event],np.arange(len(event),dtype=np.int64)),
        'source_relative_clock':code(x[source],ticks[source]-ticks[source[0]]),
        'prep_relative_clock':code(x[event],ticks[event]-boundary),
        'prep_absolute_clock':code(x[event],ticks[event]),
        # Deliberately separate source-to-motor lag; scalar physical timing,
        # not semantic authority. A source-only clock quotient loses it.
        'motor_lag_from_first_source':int(ticks[-1]-ticks[source[0]])
    }
def distance(a,b):
    n=max(float(np.linalg.norm(a)),float(np.linalg.norm(b)))
    return float(np.linalg.norm(a-b)/n)if n>1e-15 else None
