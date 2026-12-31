"""M128 detached source-qualified inventory for discovered physical domains.

Frozen self-supervised numerical geometry (no action labels) is separate
from mutable witnessed support observations. Paired stable and calibrated
support selects a candidate; current domain field is the aggregate of
admitted independent source records. Revocation invalidates stale
receipts and exactly preserves unrelated domain aggregates.
"""
from dataclasses import dataclass,field,astuple,replace
import numpy as np
from .intervention_geometry import _pin
from .paired_physical_embedding import PairEmbedding,nearest

def _point(x,width):
    a=np.asarray(x,float)
    if a.shape!=(width,) or not np.isfinite(a).all():raise ValueError('finite observed physical signature')
    return tuple(map(float,a))

def _seal(x):object.__setattr__(x,'_seal',x.digest());return x

@dataclass(frozen=True)
class Geometry:
    source_pin:str
    fit_source_pins:tuple
    fit_participants:tuple
    cal_sources:tuple
    cal_participants:tuple
    center:tuple
    scale:tuple
    directions:tuple
    centers:tuple
    limits:tuple # per domain: (max distance, min winner margin) or None
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('physical-domain-geometry.v1',self.source_pin,self.fit_source_pins,self.fit_participants,self.cal_sources,self.cal_participants,self.center,self.scale,self.directions,self.centers,self.limits))
    def current(self):return self._seal==self.digest()
    def classify(self,x):
        p=np.asarray(_point(x,len(self.center)),float);v=((p-np.asarray(self.center))/np.asarray(self.scale))@np.asarray(self.directions)
        d=np.sum((np.asarray(self.centers)-v)**2,axis=1);ix=np.argsort(d);return int(ix[0]),float(d[ix[0]]),float((d[ix[1]]-d[ix[0]])/max(float(d[ix[1]]),1e-12))
    def match(self,x,y):
        a,da,ma=self.classify(x);b,db,mb=self.classify(y)
        lim=self.limits[a]
        return a if a==b and lim is not None and max(da,db)<=lim[0] and min(ma,mb)>=lim[1] else None

def build_geometry(source_pin,fit_source_pins,fit_participants,model,dim,centers,cal_pairs):
    if type(source_pin)is not str or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin) or type(model)is not PairEmbedding or not 1<=dim<=model.directions.shape[1]:raise ValueError('source-qualified frozen geometry')
    c=np.asarray(centers,float)
    if c.ndim!=2 or c.shape[1]!=dim or len(c)<2 or not np.isfinite(c).all():raise ValueError('finite physical centers')
    fit=tuple(sorted(set(fit_source_pins)));people=tuple(sorted(set(fit_participants)))
    if not fit or not people:raise ValueError('identified FIT source provenance')
    g=Geometry(source_pin,fit,people,(),(),tuple(map(float,model.center)),tuple(map(float,model.scale)),tuple(tuple(map(float,v)) for v in model.directions[:,:dim]),tuple(tuple(map(float,v)) for v in c),(None,)*len(c))
    stats=[[] for _ in c];seen=set();cal_people=set()
    for source,participant,x,y in cal_pairs:
        if source in seen or source in fit or participant in people:raise ValueError('independent source CAL')
        seen.add(source);cal_people.add(participant);a,da,ma=g.classify(x);b,db,mb=g.classify(y)
        if a==b:stats[a].append((participant,max(da,db),min(ma,mb)))
    limits=[]
    for z in stats:
        if len(set(v[0] for v in z))<3:limits.append(None)
        else:limits.append((float(np.quantile([v[1] for v in z],.90)),float(np.quantile([v[2] for v in z],.10))))
    return _seal(replace(g,cal_sources=tuple(sorted(seen)),cal_participants=tuple(sorted(cal_people)),limits=tuple(limits)))

@dataclass(frozen=True)
class DomainObservation:
    source:str
    participant:str
    before:tuple
    after:tuple
    domain:int
    def digest(self):return _pin(('physical-domain-observation.v1',astuple(self)))

@dataclass(frozen=True)
class Inventory:
    geometry_pin:str
    observations:tuple
    retired:tuple=()
    blocked:bool=False
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('physical-domain-inventory.v1',self.geometry_pin,tuple(astuple(v) for v in self.observations),self.retired,self.blocked))
    def current(self):return self._seal==self.digest()
    def field(self,domain):
        rows=[v for v in self.observations if v.domain==domain]
        if len({v.participant for v in rows})<2:return None
        return tuple(map(float,np.mean([(np.asarray(v.before)+np.asarray(v.after))*.5 for v in rows],axis=0)))
    def proof(self,domain):return tuple(v.digest() for v in self.observations if v.domain==domain)

def empty(geometry,expected_geometry):
    if type(geometry)is not Geometry or not geometry.current() or geometry.digest()!=expected_geometry:raise ValueError('current geometry')
    return _seal(Inventory(expected_geometry,()))
def verify(g,o,gp,op):
    if type(g)is not Geometry or not g.current() or g.digest()!=gp or type(o)is not Inventory or not o.current() or o.digest()!=op or o.geometry_pin!=gp or o.blocked:raise ValueError('stale geometry/inventory')

def add(g,o,source,participant,x,y,*,expected_geometry,expected_owner):
    verify(g,o,expected_geometry,expected_owner)
    if type(source)is not str or not source or type(participant)is not str or not participant or source in o.retired or source in g.fit_source_pins or source in g.cal_sources or participant in g.fit_participants or participant in g.cal_participants or source in {v.source for v in o.observations}:raise ValueError('distinct witnessed support source')
    domain=g.match(x,y)
    if domain is None:return None
    v=DomainObservation(source,participant,_point(x,len(g.center)),_point(y,len(g.center)),domain)
    return _seal(replace(o,observations=tuple(sorted(o.observations+(v,),key=lambda v:v.source))))

def revoke(g,o,source,*,expected_geometry,expected_owner):
    verify(g,o,expected_geometry,expected_owner)
    if source in g.fit_source_pins or source in g.cal_sources:return _seal(replace(o,blocked=True,retired=tuple(sorted(o.retired+(source,)))))
    if source not in {v.source for v in o.observations}:raise ValueError('current support source required')
    return _seal(replace(o,observations=tuple(v for v in o.observations if v.source!=source),retired=tuple(sorted(o.retired+(source,)))))

@dataclass(frozen=True)
class DomainReceipt:
    geometry_pin:str
    owner_pin:str
    pair_pin:str
    domain:int
    field:tuple
    proof:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('physical-domain-candidate.v1',self.geometry_pin,self.owner_pin,self.pair_pin,self.domain,self.field,self.proof))

def admit(g,o,x,y,*,expected_geometry,expected_owner):
    verify(g,o,expected_geometry,expected_owner);d=g.match(x,y)
    if d is None:return None
    f=o.field(d)
    if f is None:return None
    pair=_pin((_point(x,len(g.center)),_point(y,len(g.center))))
    return _seal(DomainReceipt(expected_geometry,expected_owner,pair,d,f,o.proof(d)))

def resolve(g,o,receipt,x,y,*,expected_geometry,expected_owner,expected_receipt):
    if type(receipt)is not DomainReceipt or receipt._seal!=receipt.digest() or receipt.digest()!=expected_receipt or receipt.owner_pin!=expected_owner or receipt.geometry_pin!=expected_geometry:return None
    try:canonical=admit(g,o,x,y,expected_geometry=expected_geometry,expected_owner=expected_owner)
    except ValueError:return None
    return receipt.field if canonical==receipt else None
