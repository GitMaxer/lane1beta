"""Frozen reference calibration with current canonical source authority.

A cross-context running average is allowed only as a control. An admitted
lease fixes the reference and 64D calibration, and rebinds to a verified new
HKB generation without recalibration or stale source reads. Scope: bounded
3×3×3 categorical fixture, immutable calibration; no native write.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from .factor_frame import features,NAMES,SIMPLEX
from . import spherical_frame as sphere
from .authority import issue,issued,current
from .fixture import Source
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require

ALL=tuple((x,y,c)for c in range(3)for x in range(3)for y in range(3))

@dataclass(frozen=True)
class ReferenceLease:
    calibration:object
    references:tuple
    source_pin:str
    owner_digest:str
    axes:tuple
    locations:tuple
    theta:tuple
    parent:str|None
    guard:tuple
    def digest(self):
        return sha256(json.dumps(dict(calibration=self.calibration.digest(),references=self.references,source_pin=self.source_pin,owner_digest=self.owner_digest,axes=self.axes,locations=self.locations,theta=self.theta,parent=self.parent,guard=self.guard),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check_source(source):
    require(type(source)is Source and source.model.current(source.owner),'current issued contextual source')

def source_guard(source,queries):
    check_source(source);require(type(queries)is tuple and len(queries)==3,'guard per context');result=[];used=set();cached={};generation=source.owner.digest()
    for c,Q in enumerate(queries):
        rows=observations(source.owner,Q,FACETS,'validate');require(len(rows)>=24,'independent guard floor');correct=0
        for r in rows:
            require(r.location==source.locations[c] and not used.intersection(r.groups),'independent guard context and groups');used.update(r.groups)
            x,y,z=(r.labels[FACETS.index(v)]for v in source.axes);key=(x,y,c)
            if key not in cached:cached[key]=int(np.argmax(source.posterior(key)))
            correct+=int(cached[key]==z)
        require(correct==len(rows),'full guard source label agreement');result.append((c,correct,len(rows),sha256(json.dumps([(r.entity,r.pins)for r in rows],separators=(',',':')).encode()).hexdigest()))
    require(source.owner.digest()==generation,'stable owner through guard');return tuple(result)

def compile(source,guard,seed):
    check_source(source);g=source_guard(source,guard);cal=sphere.fit(source,ALL,seed)
    refs=tuple(((x,y),tuple(map(float,np.mean([source.posterior((x,y,c))for c in range(3)],axis=0))))for x in range(3)for y in range(3))
    return issue(ReferenceLease(cal,refs,source.model.source_pin,source.owner.digest(),source.axes,source.locations,source.model.topology,None,g))

def fields(source,lease,visible):
    # Do not compute a live cross-context mean only to discard it. The fixed
    # reference needs one current posterior, rather than five source reads.
    require(visible in ALL,'observed categorical tuple');x,y,c=visible;q,d,k=SIMPLEX[x],SIMPLEX[y],SIMPLEX[c]
    p=np.asarray(source.posterior(visible));require(p.shape==(3,)and np.isfinite(p).all()and np.all(p>=0)and abs(float(p.sum())-1)<1e-8,'finite current posterior')
    rel=p@SIMPLEX;ref=np.asarray(dict(lease.references)[visible[:2]]);delta=(p-ref)@SIMPLEX
    return dict(zip(NAMES,(q,d,k,rel,np.kron(q,d),np.kron(k,rel),delta),strict=True))

def frame_arrays(initial,vals):
    out=np.zeros(64);k=len(initial.frame.blocks)
    for i,b in enumerate(initial.frame.blocks):
        v=np.asarray(vals[b.name]);basis=np.asarray(b.basis);E=np.asarray(b.embedding);u=np.asarray(initial.radii[i]);delta=v-np.asarray(b.mean);z=delta@basis/initial.bounds[i]
        if np.linalg.norm(delta-basis@(basis.T@delta))>1e-8:return 'unsupported_rank',None
        n=float(np.linalg.norm(z))
        if n>1+1e-10:return 'unsupported_radius',None
        out+=(E@z+u*math.sqrt(max(0.,1-n*n)))/math.sqrt(k)
    require(abs(np.linalg.norm(out)-1)<1e-8,'unit carrier');return 'encoded',out

def encode(source,lease,visible):
    require(type(lease)is ReferenceLease and issued(lease) and issued(lease.calibration),'issued immutable reference lease');check_source(source)
    require(current(lease,source,lease.source_pin) and source.owner.digest()==lease.owner_digest and source.axes==lease.axes and source.locations==lease.locations and source.model.topology==lease.theta,'stale source lease')
    require(visible in ALL,'bounded observed typed tuple')
    return frame_arrays(lease.calibration,fields(source,lease,visible))

def inverse(source,lease,vector):
    require(type(lease)is ReferenceLease and current(lease,source,lease.source_pin) and issued(lease.calibration),'current immutable lease')
    z=np.asarray(vector,float);require(z.shape==(64,)and np.isfinite(z).all()and abs(np.linalg.norm(z)-1)<1e-8,'finite unit reference carrier')
    back=sphere.inverse(lease.calibration,z)
    return {b.name:np.asarray(b.basis)@back[b.name]+np.asarray(b.mean)for b in lease.calibration.frame.blocks}

def advance(old_source,new_source,lease,guard):
    """Explicit CAS-style transition; no silent stale or changed protected row."""
    check_source(old_source);check_source(new_source);require(type(lease)is ReferenceLease and current(lease,old_source,lease.source_pin) and old_source.owner.digest()==lease.owner_digest,'old current reference lease')
    require(old_source.owner.digest()!=new_source.owner.digest() and not old_source.model.current(new_source.owner),'distinct canonical M generation')
    require(new_source.axes==lease.axes and new_source.locations==lease.locations and new_source.model.topology==lease.theta,'fixed typed calibration topology')
    receipts=source_guard(new_source,guard);next_lease=issue(ReferenceLease(lease.calibration,lease.references,new_source.model.source_pin,new_source.owner.digest(),lease.axes,lease.locations,lease.theta,lease.digest(),receipts))
    stable=[];affected=[]
    for k in ALL:
        a,old=encode(old_source,lease,k);b,new=encode(new_source,next_lease,k)
        require(a==b=='encoded','new source revision outside calibrated rank or radius')
        expected=fields(new_source,next_lease,k);actual=inverse(new_source,next_lease,new)
        require(max(float(np.max(abs(expected[n]-actual[n])))for n in actual)<1e-8,'exact revised feature inverse')
        if np.array_equal(old_source.posterior(k),new_source.posterior(k)):
            require(np.array_equal(old,new),'unchanged local posterior must preserve exact carrier');stable.append(k)
        else:affected.append(k)
    return next_lease,dict(protected=tuple(stable),affected=tuple(affected),old_owner=lease.owner_digest,new_owner=next_lease.owner_digest,theta_fixed=True,calibration=lease.calibration.digest(),guard=receipts)
