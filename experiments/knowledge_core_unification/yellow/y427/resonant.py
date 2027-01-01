"""An isolated HKB -> native basal AMPA probe. No production hooks or weights.

The immutable Field values, not the key or expected answer, are encoded in
four disjoint channels/facet. g is a separate spatial controller. The native
CA3 route, hippocampal apical receiver, A1 and neuronal dynamics remain intact.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np


def digest(x):
    return sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()

@dataclass(frozen=True)
class Packet:
    payload: bytes
    source_pin: str
    h_sha: str

    @classmethod
    def from_field(cls, field, source_pin):
        if not isinstance(source_pin,str) or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin):
            raise ValueError('source pin')
        x=np.zeros((64,4),dtype='<f8'); used=set()
        for i,l,p in field.rows:
            if type(i) is not int or not 0<=i<64 or i in used or type(l) is not int or not 0<=l<=63:
                raise ValueError('facet or level')
            a=np.asarray(p,dtype=float)
            if a.shape!=(3,) or not np.isfinite(a).all() or min(a)<0 or abs(sum(a)-1)>1e-8:
                raise ValueError('simplex')
            x[i]=(*a,l/63);used.add(i)
        if not used: raise ValueError('empty field')
        b=x.tobytes();return cls(b,source_pin,sha256(b).hexdigest())

    def h(self):
        if len(self.payload)!=2048 or sha256(self.payload).hexdigest()!=self.h_sha:
            raise ValueError('tampered payload')
        return np.frombuffer(self.payload,dtype='<f8').reshape(64,4)


def make_drive(packet, g, budget, *, sham=False):
    '''Two zones of 128 cells each; four channels for a facet never merge.

    Controller g is zone/cell gain, not HKB or source identity. Normalization
    is per request, so absolute amplitudes *after* gating may lose scale.
    Sham permutes within-zone coordinates; preserves configured dosage.
    '''
    g=np.asarray(g,dtype=float)
    if g.shape not in ((2,),(2,128)) or not np.isfinite(g).all() or min(g.ravel())<0 or max(g.ravel())>1:
        raise ValueError('g must be bounded and shape-compatible')
    if not np.isfinite(budget) or budget<0: raise ValueError('budget')
    weighted=packet.h().reshape(2,128)*g.reshape(2,-1)
    total=weighted.sum()
    if budget and not total: raise ValueError('no active mass')
    d=weighted*(budget/total) if total else weighted
    if sham: d=np.roll(d,shift=17,axis=1)
    return d


def pre_delta(drive):
    '''Fixed signed fold into existing 64D CA3 cue; no label-dependent map.

    Configured L1 mass before native normalization. Units are NOT basal
    conductance and this intentionally lossy channel is a localization control.
    '''
    d=np.asarray(drive,dtype=float).reshape(64,4)
    delta=d@np.array([1.,-1.,1.,-1.]);mass=np.abs(delta).sum();total=d.sum()
    if total and not mass: raise ValueError('pre projection null')
    return delta*(total/mass) if mass else delta
