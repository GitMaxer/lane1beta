"""Tuple-local, source-observed confidence decision with a separate guard.

Not a conditional conformal guarantee. An epistemic assertion (one licensed
candidate, multi-valued/uncertain, or refused) differs from a native token.
Exact local FIT count slices must agree with the canonical source model.
CAL provides independent corroboration; held labels never enter this code.
"""
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
import json
import numpy as np
from .authority import issue,issued,current
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS

def evidence(source,queries,partition,c):
    out=[]
    for r in observations(source.owner,queries,FACETS,partition):
        x,y,z=(r.labels[FACETS.index(v)]for v in source.axes)
        out.append(((x,y,c),z,r.entity,tuple(r.groups),tuple(r.pins),tuple(r.labels)))
    return out
from .wave22_factor_local import posterior as factor_posterior
from .context_reference_lease import ALL
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class LocalStateLease:
    source_pin:str
    owner_pin:str
    theta:tuple
    axes:tuple
    policy:str
    threshold:float
    rows:tuple
    guards:tuple
    support_policy:tuple
    def digest(self):
        return sha256(json.dumps(vars(self),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compile(source,cohorts,*,policy='fit_threshold',threshold=.8,min_fit=6,min_cal=2,min_guard=.85):
    m=source.model;owner=source.owner;axes=tuple(source.axes);locations=source.locations;generation=owner.digest()
    require(m.current(owner) and m.method=='local_shared_theta','exact current source chart')
    require(policy in ('fit_threshold','fit_cal_corroborated') and type(threshold)is float and .5<threshold<1,'fixed explicit qualification policy')
    require(type(min_fit)is int and min_fit>=2 and type(min_cal)is int and min_cal>=2 and 0<min_guard<=1,'bounded independent support')
    rows=[];guards=[]
    from types import SimpleNamespace
    pinned=SimpleNamespace(model=m,owner=owner,axes=axes,locations=locations)
    for c in range(3):
        F=evidence(pinned,cohorts[c][0],'fit',c)
        C=evidence(pinned,cohorts[c][1],'validate',c)
        G=evidence(pinned,cohorts[c][2],'validate',c)
        require(len(set(r[2]for r in F+C+G))==len(F+C+G) and len({g for r in F+C+G for g in r[3]})==sum(len(r[3])for r in F+C+G),'disjoint independent FIT CAL GUARD')
        counts=Counter((k,z)for k,z,*_ in F);cal=Counter((k,z)for k,z,*_ in C)
        local={}
        for k in ALL:
            if k[2]!=c:continue
            n=tuple(counts[k,j]for j in range(3));t=tuple(cal[k,j]for j in range(3))
            p=factor_posterior(owner,m,axes,k[:2],c,diagnostic=True)
            flat=np.asarray(n,float)+1/27;flat/=flat.sum()
            require(np.array_equal(p,flat),'strong direct conditional-count control parity')
            z=int(np.argmax(p))
            support=sum(n)>=min_fit and (policy=='fit_threshold' or sum(t)>=min_cal)
            corroborated=policy=='fit_threshold' or (sum(t)>0 and t[z]/sum(t)>=threshold)
            state=(z if p[z]>=threshold and corroborated else 3)if support else None
            # A local epistemic decision cannot couple to another tuple just
            # because global normalization changes or confidence is shared.
            witness=sha256(json.dumps(sorted(g[2:]for g in F+C+G if g[0]==k),separators=(',',':')).encode()).hexdigest()
            local[k]=state;rows.append((k,n,t,tuple(map(float,p)),state,witness))
        supported=[(k,z)for k,z,*_ in G if local[k]is not None]
        confident=[(k,z)for k,z in supported if local[k]!=3]
        correct=sum(local[k]==z for k,z in confident);covered=sum(local[k]in (3,z)for k,z in supported)
        guard=bool(m.qualified[c] and covered>=min_guard*len(G) and (not confident or correct>=threshold*len(confident)))
        guards.append((c,guard,len(G),len(supported),len(confident),correct,covered))
    require(source.model is m and source.owner is owner and tuple(source.axes)==axes and source.locations==locations and owner.digest()==generation and m.current(owner),'stable source generation through local compile')
    return issue(LocalStateLease(m.source_pin,generation,m.topology,axes,policy,threshold,tuple(rows),tuple(guards),(min_fit,min_cal,min_guard)))

def query(source,lease,key):
    require(type(lease)is LocalStateLease and issued(lease) and current(lease,source,lease.source_pin) and source.owner.digest()==lease.owner_pin and source.model.topology==lease.theta and source.axes==lease.axes,'current exact local state authority')
    if key not in ALL or not lease.guards[key[2]][1]:return 'refused',None
    row=next(r for r in lease.rows if r[0]==key)
    state=row[4]
    return ('refused',None)if state is None else ('uncertain',3)if state==3 else ('singleton',state)

def summarize(source,lease,truth):
    # Test-only caller supplies independent held empirical state, never used
    # by compile/query. Non-coverage never silently turns into "unknown".
    rr=[]
    for key in ALL:
        status,state=query(source,lease,key);rr.append(dict(key=key,status=status,state=state,truth=truth[key],correct=state==truth[key]))
    return rr
