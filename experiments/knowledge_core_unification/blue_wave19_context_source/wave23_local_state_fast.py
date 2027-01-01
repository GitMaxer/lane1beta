"""One private verified canonical source read + isolated-factor batch.
Exactly equivalent to local state authority, including independent witnesses,
guards and abstention. Never trust a stale mutable carrier/query dictionary."""
from hashlib import sha256
from collections import Counter
import json,time
import numpy as np
from .wave23_local_state import LocalStateLease
from .authority import issue,issued,current
from .wave22_cached_read import read
from .context_reference_lease import ALL
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_junction.junction import _validate
from ..blue_wave17_hypergraph.benchmark import FACETS

def compile_fast(source,cohorts,*,policy='fit_threshold',threshold=.8,min_fit=6,min_cal=2,min_guard=.85):
    m=source.model;owner=source.owner;axes=tuple(source.axes);locations=source.locations;generation=owner.digest()
    require(m.current(owner) and m.method=='local_shared_theta','exact issued canonical chart')
    require(policy in ('fit_threshold','fit_cal_corroborated') and type(threshold)is float and .5<threshold<1,'fixed explicit qualification policy')
    require(type(min_fit)is int and min_fit>=2 and type(min_cal)is int and min_cal>=2 and 0<min_guard<=1,'bounded independent support')
    parsed,locs,pin=read(owner,cohorts)
    require(locs==locations==m.locations and pin==m.source_pin and m.facets==FACETS,'verified identical chart source roster')
    ids=tuple(m.facets.index(v)for v in axes);target=ids[2];known=set(ids[:2])
    require(len(set(ids))==3,'distinct typed coordinates');_validate(m.topology,len(m.facets))
    rows=[];guards=[]
    for c,parts in enumerate(parsed):
        factors=m.charts[c];require(tuple((f.axes,f.separator)for f in factors)==m.topology,'actual chart topology')
        f=[f for f in factors if set(f.axes)==set(ids)and set(f.separator)<=known and target not in f.separator]
        require(len(f)==1 and f[0].mode=='local','isolated separator fully observed')
        f=f[0];support=f.support
        def convert(data):
            out=[]
            for r in data:
                x,y,z=(r.labels[i]for i in ids)
                out.append(((x,y,c),z,r.entity,tuple(r.groups),tuple(r.pins),tuple(r.labels)))
            return out
        F,C,G=map(convert,parts);counts=Counter((k,z)for k,z,*_ in F);cal=Counter((k,z)for k,z,*_ in C)
        witness={}
        for g in F+C+G:witness.setdefault(g[0],[]).append(g[2:])
        local={}
        for k in ALL:
            if k[2]!=c:continue
            n=tuple(counts[k,j]for j in range(3));t=tuple(cal[k,j]for j in range(3))
            cue={ids[0]:k[0],ids[1]:k[1]};ix=tuple(cue.get(i,slice(None))for i in f.axes)
            require(support[ix].sum()>0 and np.array_equal(np.asarray(n),support[ix]),'independent verified exact factor count parity')
            p=np.asarray(support[ix],float)+1/float(support.size);p/=p.sum()
            z=int(np.argmax(p))
            supported=sum(n)>=min_fit and (policy=='fit_threshold'or sum(t)>=min_cal)
            corroborated=policy=='fit_threshold'or(sum(t)>0 and t[z]/sum(t)>=threshold)
            state=(z if p[z]>=threshold and corroborated else 3)if supported else None
            pinrow=sha256(json.dumps(sorted(witness.get(k,[])),separators=(',',':')).encode()).hexdigest()
            local[k]=state;rows.append((k,n,t,tuple(map(float,p)),state,pinrow))
        observed=[(k,z)for k,z,*_ in G if local[k]is not None]
        confident=[(k,z)for k,z in observed if local[k]!=3]
        correct=sum(local[k]==z for k,z in confident);covered=sum(local[k]in(3,z)for k,z in observed)
        guard=bool(m.qualified[c] and covered>=min_guard*len(G) and (not confident or correct>=threshold*len(confident)))
        guards.append((c,guard,len(G),len(observed),len(confident),correct,covered))
    require(m.current(owner) and source.model is m and source.owner is owner and tuple(source.axes)==axes and source.locations==locations and owner.digest()==generation,'exact stable canonical chart through batch')
    return issue(LocalStateLease(m.source_pin,generation,m.topology,axes,policy,threshold,tuple(rows),tuple(guards),(min_fit,min_cal,min_guard)))

def query_batch(source,lease):
    require(type(lease)is LocalStateLease and issued(lease) and current(lease,source,lease.source_pin) and source.owner.digest()==lease.owner_pin and source.model.topology==lease.theta and source.axes==lease.axes,'current exact local state authority')
    out=tuple((k,('refused'if s is None or not lease.guards[k[2]][1]else 'uncertain'if s==3 else 'singleton'),s if lease.guards[k[2]][1]else None)for k,n,t,p,s,w in lease.rows)
    require(tuple(r[0]for r in out)==ALL,'exact complete tuple roster')
    return out
