"""Path-independent direct observed tuple authority, diagnostic candidate.

Unlike the chart inference guard, this never asserts an inferred law or
novel tuple: each state needs independent FIT, CAL and GUARD observations
of the very same visible pair. Global model predecessor is not consulted.
Insufficient independent evidence is refused, not mislabeled 'unknown'.
A qualified singleton is a source-side hypothesis, not a native token.
"""
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
import json
import numpy as np
from .authority import issue,issued,current
from .wave22_cached_read import read
from .context_reference_lease import ALL
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_hypergraph.benchmark import FACETS

@dataclass(frozen=True)
class DirectTuple:
    source_pin:str
    owner_pin:str
    axes:tuple
    theta:tuple
    rows:tuple
    threshold:float
    support_policy:tuple
    def digest(self):return sha256(json.dumps(vars(self),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compile(source,cohorts,*,threshold=.8,min_fit=6,min_cal=2,min_guard=2):
    m=source.model;owner=source.owner;axes=tuple(source.axes);locations=source.locations;generation=owner.digest()
    require(m.current(owner) and m.method=='local_shared_theta','exact current source chart identity')
    require(type(threshold)is float and .5<threshold<1 and all(type(n)is int and n>=2 for n in (min_fit,min_cal,min_guard)),'predeclared direct evidence policy')
    parsed,locs,pin=read(owner,cohorts)
    require(locs==locations==m.locations and pin==m.source_pin and m.facets==FACETS,'verified identical chart roster')
    ids=tuple(m.facets.index(v)for v in axes);rows=[]
    for c,parts in enumerate(parsed):
        tables=[];witness={}
        for part in parts:
            counts=Counter()
            for r in part:
                x,y,z=(r.labels[i]for i in ids);k=x,y,c;counts[k,z]+=1
                witness.setdefault(k,[]).append((r.entity,tuple(r.groups),tuple(r.pins),tuple(r.labels)))
            tables.append(counts)
        for k in ALL:
            if k[2]!=c:continue
            u,v,g=[tuple(t[k,z]for z in range(3))for t in tables]
            status='refused';state=None
            if sum(u)>=min_fit and sum(v)>=min_cal and sum(g)>=min_guard:
                p=np.asarray(u,float)+1/27.;p/=p.sum();z=int(p.argmax())
                if p[z]>=threshold and v[z]/sum(v)>=threshold and g[z]/sum(g)>=threshold:
                    status='direct_singleton_candidate';state=z
                # Distinct competing actual CAL+GUARD source labels, plus
                # mixed independent FIT. A lack of observations is refusal.
                elif p[z]<threshold and sum(n>0 for n in (v[j]+g[j]for j in range(3)))>=2:
                    status='direct_uncertain_candidate';state=3
            proof=sha256(json.dumps(sorted(witness.get(k,[])),separators=(',',':')).encode()).hexdigest()
            rows.append((k,u,v,g,status,state,proof))
    require(m.current(owner) and source.model is m and source.owner is owner and tuple(source.axes)==axes and source.locations==locations and owner.digest()==generation,'exact stable canonical chart through direct tuple capture')
    return issue(DirectTuple(m.source_pin,generation,axes,m.topology,tuple(rows),threshold,(min_fit,min_cal,min_guard)))

def query_batch(source,lease):
    require(type(lease)is DirectTuple and issued(lease) and current(lease,source,lease.source_pin) and source.owner.digest()==lease.owner_pin and source.axes==lease.axes and source.model.topology==lease.theta,'current direct tuple authority')
    return tuple((r[0],r[4],r[5])for r in lease.rows)
