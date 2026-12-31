"""Wave18F: source-qualified context charts with shared topology and local M.

Each context is an observed native HKB location. All source groups and entity
identities are independent across FIT/TUNE/GUARD. Select shared topology with
within-context FIT evidence (not averaging incompatible laws). Local predictive
counts can borrow pooled pseudocounts only when independently supported.
Never write inferred probabilities into the canonical factual owner.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,weakref,math
import numpy as np
from ..hkb.contract import require,encode
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body,_counts
from ..blue_wave17_junction.junction import structure,_validate
_ISSUED={}
MODES=('local','pool','shrink')

@dataclass(frozen=True)
class Factor:
    axes:tuple
    separator:tuple
    pool:tuple
    local:tuple
    mode:str
    def conditional(self,alpha=1.):
        p=np.asarray(self.pool,float);a=np.asarray(self.local,float)
        if self.mode=='pool':a=p
        if self.mode=='shrink':a=a+16.*p/max(1,p.sum())
        a=(a+alpha/a.size).reshape((3,)*len(self.axes))
        axis=tuple(i for i,j in enumerate(self.axes)if j not in self.separator)
        return a/a.sum(axis=axis,keepdims=True)
    @property
    def support(self):
        # Pooled support alone cannot qualify a novel local stratum.
        return np.asarray(self.local).reshape((3,)*len(self.axes))

@dataclass(frozen=True)
class Model:
    owner:str
    facets:tuple
    locations:tuple
    topology:tuple
    source_pin:str
    charts:tuple
    qualified:tuple
    method:str
    execution_permitted:bool=False
    def digest(self):return sha256(encode(dict(owner=self.owner,facets=self.facets,locations=self.locations,topology=self.topology,source=self.source_pin,charts=[[(f.axes,f.separator,f.pool,f.local,f.mode)for f in c]for c in self.charts],qualified=self.qualified,method=self.method,execution=self.execution_permitted))).hexdigest()
    def current(self,owner):
        e=_ISSUED.get(id(self));return type(owner)is ExperienceCore and e is not None and e[0]() is self and e[1]==self.digest() and self.owner==owner.digest()

def seal(m):
    i=id(m);_ISSUED[i]=(weakref.ref(m,lambda _,i=i:_ISSUED.pop(i,None)),m.digest());return m

def _factors(x,pool,st,mode):
    return tuple(Factor(a,s,tuple(map(int,_counts(pool,a))),tuple(map(int,_counts(x,a))),mode)for a,s in st)

def _log(f,y):return np.log(f.conditional()[tuple(y[:,f.axes].T)])
def _ll(factors,y):return sum((_log(f,y)for f in factors),np.zeros(len(y)))
def _bic(st,X):
    d=sum(3**len(a)-3**len(s)for a,s in st)
    return sum(float(_ll(_factors(x,x,st,'local'),x).sum())-.5*d*math.log(len(x))for x in X)

def choose_topology(X):
    pool=np.vstack(X);d=pool.shape[1];options={structure(pool),*(structure(x)for x in X),tuple(((i,),())for i in range(d))}
    # All topology candidates were generated on independent FIT only.
    st=max(sorted(options),key=lambda q:(_bic(q,X),-sum(3**len(a)-3**len(s)for a,s in q)))
    _validate(st,d);return st

def _params(st):return sum(3**len(a)-3**len(s)for a,s in st)
def _adaptive(x,pool,st,tune):
    opts={m:_factors(x,pool,st,m)for m in MODES};out=[]
    for j in range(len(st)):
        # Equal parameter allocation, guard not consulted. If tied, share.
        best=max(('pool','shrink','local'),key=lambda m:float(_log(opts[m][j],tune).sum()))
        out.append(opts[best][j])
    return tuple(out)

def _lower(delta):
    return float(delta.mean()-1.96*delta.std(ddof=1)/math.sqrt(len(delta)))

def fit(owner,cohorts,facets):
    require(type(owner)is ExperienceCore and type(cohorts)is tuple and 2<=len(cohorts)<=8,'owner and bounded contextual charts')
    generation=owner.digest();scope=json.loads(owner.snapshot())['payload']['scope'];_,body=owner.views()
    parsed=[];ids=set();groups=set();locs=[]
    for fq,tq,gq in cohorts:
        require(min(len(fq),len(tq),len(gq))>=24,'independent minima')
        parts=[_observations_on_body(body,scope,q,facets,part)for q,part in ((fq,'fit'),(tq,'validate'),(gq,'validate'))]
        loc=parts[0][0].location;require(loc not in locs and all(r.location==loc for part in parts for r in part),'unique actual context chart')
        locs.append(loc)
        for part in parts:
            for r in part:
                require(r.entity not in ids and not groups.intersection(r.groups),'cross-context independent source')
                ids.add(r.entity);groups.update(r.groups)
        parsed.append(parts)
    require(owner.digest()==generation,'stable owner')
    X=[np.asarray([r.labels for r in o[0]])for o in parsed];T=[np.asarray([r.labels for r in o[1]])for o in parsed];G=[np.asarray([r.labels for r in o[2]])for o in parsed];pool=np.vstack(X);d=pool.shape[1]
    st=choose_topology(X);dense=((tuple(range(d)),()),);ind=tuple(((i,),())for i in range(d));p_st=structure(pool)
    candidates={
      'adaptive':tuple(_adaptive(x,pool,st,t)for x,t in zip(X,T)),
      'local_shared_theta':tuple(_factors(x,pool,st,'local')for x in X),
      'pooled_shared_theta':tuple(_factors(x,pool,st,'pool')for x in X),
      'local_theta':tuple(_factors(x,pool,structure(x),'local')for x in X),
      'pooled_theta':tuple(_factors(x,pool,p_st,'pool')for x in X),
      'local_dense':tuple(_factors(x,pool,dense,'local')for x in X),
      'local_independent':tuple(_factors(x,pool,ind,'local')for x in X),
    }
    # Control exactly same learned chart allocation but wrong observed context.
    candidates['context_sham']=candidates['adaptive'][1:]+candidates['adaptive'][:1]
    audit={k:[]for k in candidates};qual=[]
    for i,y in enumerate(G):
        scores={k:_ll(v[i],y)for k,v in candidates.items()};base=scores['local_independent']
        for k,m in candidates.items():
            delta=scores[k]-base
            audit[k].append(dict(nll=float(-scores[k].mean()),gain_lower=_lower(delta),modes=[f.mode for f in m[i]],parameters=sum(3**len(f.axes)-3**len(f.separator)for f in m[i])))
        # Conservative held gate: independently beat local independent and
        # stay within a .05 NLL budget of the strongest local/pooled comparator.
        best=max(('local_shared_theta','pooled_shared_theta','local_theta','pooled_theta','local_dense','local_independent'),key=lambda k:float(scores[k].mean()))
        delta=scores['adaptive']-scores[best]
        qualified=_lower(scores['adaptive']-base)>0 and _lower(delta)>=-.05
        qual.append(qualified);audit['adaptive'][-1].update(qualified=qualified,strongest_guard=best,against_best_lower=_lower(delta))
    pin=sha256(encode([(r.entity,r.pins)for p in parsed for part in p for r in part])).hexdigest()
    models={}
    for k,v in candidates.items():
        # Controls are diagnostic comparators, not qualified deployment.
        flags=tuple(qual)if k=='adaptive'else (True,)*len(locs)
        m=Model(generation,facets,tuple(locs),st,pin,v,flags,k);models[k]=seal(m)
    return models,audit

def infer(owner,model,cue,target,location,*,diagnostic=False):
    require(type(model)is Model and model.current(owner),'current issued contextual chart')
    if location not in model.locations:return 'unknown_context',None
    i=model.locations.index(location)
    if not model.qualified[i] and not diagnostic:return 'context_not_qualified',None
    require(type(cue)is dict and target in model.facets and target not in cue and set(cue)<=set(model.facets)and all(type(v)is int and 0<=v<3 for v in cue.values()),'observed cue and hidden facet')
    facets=model.facets;factors=model.charts[i];ix=tuple(cue.get(f,slice(None))for f in facets)
    # The source-support check refuses unsupported local observed strata.
    # Same actual local support for the rotated-context probability sham.
    support_factors=model.charts[(i-1)%len(model.charts)] if model.method=='context_sham' else factors
    require(tuple(f.axes for f in support_factors)==tuple(f.axes for f in factors),'context sham topology parity')
    for f in support_factors:
        local=f.support;local_ix=tuple(cue.get(facets[a],slice(None))for a in f.axes)
        if not np.any(local[local_ix]):return 'unsupported_local_stratum',None
    joint=np.ones((3,)*len(facets))
    for f in factors:
        joint*=f.conditional().reshape(tuple(3 if j in f.axes else 1 for j in range(len(facets))))
    z=joint[ix];hidden=[f for f in facets if f not in cue];axes=tuple(j for j,f in enumerate(hidden)if f!=target)
    p=z.sum(axis=axes)if axes else z;require(np.isfinite(p).all()and p.sum()>0,'finite conditional');return 'inferred_candidate_only',p/p.sum()
