"""Versioned Stage1 local codec <-> HKB f414096 level/barycentric field.
Neither layout is the global HDC working vector. No authority promotion.
"""
from dataclasses import dataclass
import numpy as np
from ..vsa2_microzones.geometry import Geometry,Typed64,Projection,decode,encode,SCHEMA, frozen

VERSION='hmce2.hkb.local-triad.v1'
HKB_PIN='f414096368ff93aa71edc0c7a39331e8c6f69b7d'

@dataclass(frozen=True)
class Adapter:
    version: str
    schema: str
    hkb_pin: str
    blocks: np.ndarray
    known: np.ndarray
    reliability: np.ndarray  # separate sidecar, HKB has no reliability slot
    execution_permitted: bool=False

def to_hkb(p):
    if type(p) is not Projection or p.spec.vertices!=3 or not p.exact_basis:
        raise ValueError('lossless adapter requires complete triad; no implicit rebin')
    t=decode(p);b=np.zeros((64,4),dtype='<f4')
    b[t.known,0]=t.level[t.known]/63;b[t.known,1:]=t.occupancy[t.known]
    return Adapter(VERSION,SCHEMA,HKB_PIN,frozen(b,'<f4'),t.known,t.reliability)

def from_hkb(a,spec=Geometry(3),width=256):
    if type(a) is not Adapter or (a.version,a.schema,a.hkb_pin,a.execution_permitted)!=(VERSION,SCHEMA,HKB_PIN,False) or spec.vertices!=3:
        raise ValueError('incompatible local codec')
    b=np.asarray(a.blocks);k=np.asarray(a.known)
    if b.shape!=(64,4) or k.shape!=(64,) or k.dtype!=bool or not np.isfinite(b).all() or np.any(b[~k]!=0):
        raise ValueError('invalid HKB layout')
    l=np.full(64,-1,dtype=np.int16)
    if np.any(b[k,0]<0) or np.any(b[k,0]>1) or not np.allclose(b[k,0]*63,np.round(b[k,0]*63),atol=5e-6,rtol=0):
        raise ValueError('explicit ordinal lattice required')
    l[k]=np.round(b[k,0]*63).astype(np.int16)
    w=b[:,1:].astype(float)
    if np.any(w<0) or not np.allclose(w[k].sum(1),1.,atol=2e-6,rtol=0):
        raise ValueError('invalid barycentric simplex')
    w[k]/=w[k].sum(1,keepdims=True)
    return encode(Typed64(spec,l,w,a.reliability,k),width)

@dataclass(frozen=True)
class JointFrame:
    """Sparse read-only bridge to the actual pinned Stream B implementation.
    Cue, witnessed evidence and inferred completions have independent masks.
    Prediction support is never included in the observed lane.
    """
    version: str
    query_sha: str
    status: str
    cue_rows: tuple
    cue_mask: int
    factual_rows: tuple
    factual_mask: int
    factual_level_mask: int
    factual_identity: str|None
    factual_anchor: str|None
    factual_status: str
    factual_groups: tuple
    factual_pins: tuple
    intervals: tuple
    inferred_rows: tuple
    inferred_mask: int
    inferred_level_mask: int
    inferred_pins: tuple
    skipped: tuple
    execution_permitted: bool=False

def read_hkb(body,packet,*,hkb_pin,compact=False):
    """Call actual body.spatial afresh instead of trusting a stale object.
    Code pin is supplied by integration/build verification, not packet data.
    Import is optional because the research tracks remain separate branches.
    """
    if hkb_pin!=HKB_PIN:raise ValueError('unqualified HKB version')
    from ...hkb.body import KnowledgeBody,Frame
    from ...hkb.spatial import SpatialRead
    from ..schema import INDEX
    if type(body) is not KnowledgeBody:raise TypeError('exact HKB body')
    r=body.spatial(packet,compact=compact);e=r.evidence
    if type(r) is not SpatialRead or type(e) is not Frame or e.query_sha!=r.query_sha or r.execution_permitted or e.execution_permitted:
        raise ValueError('unqualified read frame')
    levels={name:(status,value) for name,status,value in r.observed_levels}
    fact=[];fmask=flmask=0
    for name,status,w,groups in e.facets:
        ls,level=levels.get(name,('unknown',None))
        observed=e.status=='observed' and status=='observed' and w is not None
        if observed:
            fmask|=1<<INDEX[name]
            if ls=='observed' and level is not None:flmask|=1<<INDEX[name]
        fact.append((name,status if e.status=='observed' else e.status,tuple(w) if observed else None,
                     level if observed and ls=='observed' else None,groups,ls))
    imask=ilmask=0
    for row in r.predictions:
        imask|=1<<INDEX[row.facet]
        if row.level is not None:ilmask|=1<<INDEX[row.facet]
    return JointFrame('hmce2.hkb.read.v1',r.query_sha,r.status,r.field.rows,r.field.mask,tuple(fact),fmask,flmask,
        e.identity if e.status=='observed' else None,e.anchor if e.status=='observed' else None,e.status,e.groups,e.pins,e.intervals,
        r.predictions,imask,ilmask,r.pins,r.skipped)
