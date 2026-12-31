"""Immutable predictive sufficient-statistic update for learned overlapping cliques.

Cache only derived categorical rows and their exact current source references;
ExperienceCore remains sole actual fact owner. A same-cohort revision can
update counts by signed incidence rather than rebuilding the model or Θ.
Read the current indexed HKB frame for *every* query: merely retaining old
source pins is insufficient because new evidence may change/contradict route.
"""
from dataclasses import dataclass
from hashlib import sha256
import math,weakref
import numpy as np
from ..hkb.contract import encode,require,Query
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import observations,_cohort,_validate_disjoint
from ..blue_wave17_junction.junction import Model,Factor,_factors,_logprob,_seal

_ISSUED={}
@dataclass(frozen=True)
class Tracker:
    model:Model
    fq:tuple
    cq:tuple
    fit_rows:tuple
    cal_rows:tuple
    def digest(self):
        return sha256(encode(dict(model=self.model.digest(),fq=[sha256(q).hexdigest()for q in self.fq],cq=[sha256(q).hexdigest()for q in self.cq],fit=[(r.entity,r.labels,r.pins,r.groups,r.location)for r in self.fit_rows],cal=[(r.entity,r.labels,r.pins,r.groups,r.location)for r in self.cal_rows]))).hexdigest()
    def cache_bytes(self):
        # JSON bytes are an auditable upper proxy, not CPython heap size.
        return len(encode(dict(model=self.model.digest(),fq=[q.decode()for q in self.fq],cq=[q.decode()for q in self.cq],fit=[(r.entity,r.labels,r.pins,r.groups,r.location)for r in self.fit_rows],cal=[(r.entity,r.labels,r.pins,r.groups,r.location)for r in self.cal_rows])))

def _issue(tr):
    i=id(tr);_ISSUED[i]=(weakref.ref(tr,lambda _,i=i:_ISSUED.pop(i,None)),tr.digest());return tr

def _known(tr):
    old=_ISSUED.get(id(tr));return old is not None and old[0]() is tr and old[1]==tr.digest()

def _source(fr,cr):return sha256(encode([(p.entity,p.pins)for p in (*fr,*cr)])).hexdigest()

def compile(owner,model,fq,cq):
    require(type(model) is Model and model.current(owner) and model.method!='weighted_predictive_only','current unweighted qualified model')
    f=observations(owner,fq,model.facets,'fit');c=observations(owner,cq,model.facets,'validate');_validate_disjoint(f,c)
    require(_source(f,c)==model.source_digest and _cohort(f,c)==model.cohort_digest and model.current(owner),'source cohort mismatch')
    return _issue(Tracker(model,fq,cq,f,c))

def _validate_cal(model,factors,fr,cr):
    x=np.array([p.labels for p in fr]);y=np.array([p.labels for p in cr]);d=x.shape[1]
    independent=_factors(x,tuple(((i,),())for i in range(d)));gain=_logprob(factors,y,model.alpha)-_logprob(independent,y,model.alpha);lower=float(gain.mean()-1.96*gain.std(ddof=1)/math.sqrt(len(y)))
    # No topology re-selection on changed data. Same topology can lose CAL
    # qualification, at which point refuse rather than silently admit it.
    require(model.method=='independent' or lower>0,'fixed topology no longer CAL-qualified')
    return dict(gain=float(gain.mean()),lower=lower)

def _finish(owner,generation,prior,fr,cr,factors):
    _validate_disjoint(fr,cr);require(_cohort(fr,cr)==prior.model.cohort_digest,'source cohort changed; full qualification required')
    require(fr[0].location==prior.model.location and owner.digest()==generation,'wrong scope/changed owner')
    cal=_validate_cal(prior.model,factors,fr,cr)
    m=Model(generation,prior.model.facets,prior.model.location,tuple(factors),_source(fr,cr),prior.model.cohort_digest,prior.model.alpha,len(fr),len(cr),prior.model.method)
    require(m.theta==prior.model.theta and owner.digest()==generation,'topology/owner changed')
    return _seal(m),cal

def rebuild(owner,prior):
    """Strong exact fixed-topology rebuild; no adaptive search cost included."""
    require(type(prior) is Tracker and _known(prior),'issued prior tracker');generation=owner.digest()
    fr=observations(owner,prior.fq,prior.model.facets,'fit');cr=observations(owner,prior.cq,prior.model.facets,'validate');x=np.array([p.labels for p in fr]);factors=_factors(x,tuple((f.axes,f.separator)for f in prior.model.factors));m,cal=_finish(owner,generation,prior,fr,cr,factors)
    return _issue(Tracker(m,prior.fq,prior.cq,fr,cr)),cal

def refresh(owner,prior):
    require(type(owner) is ExperienceCore and type(prior) is Tracker and _known(prior),'issued prior tracker');generation=owner.digest()
    # Official public snapshot view: include actual journal reconstruction cost.
    _,body=owner.views();fr=list(prior.fit_rows);cr=list(prior.cal_rows);changed=[];verified=0
    for queries,old,part in ((prior.fq,fr,'fit'),(prior.cq,cr,'validate')):
        indices=[]
        for i,(q,r)in enumerate(zip(queries,old,strict=True)):
            frame=body.read(q)
            if frame.status!='observed' or tuple(frame.pins)!=r.pins:indices.append(i)
            else:verified+=1
        if indices:
            observed=observations(owner,tuple(queries[i]for i in indices),prior.model.facets,part)
            for i,new in zip(indices,observed,strict=True):changed.append((part,old[i],new));old[i]=new
    require(owner.digest()==generation,'owner changed during refresh')
    factors=[];changed_cells=0
    for f in prior.model.factors:
        x=np.array(f.counts,dtype=np.int64).reshape((3,)*len(f.axes));old=x.copy()
        for part,before,after in changed:
            if part!='fit':continue
            a=tuple(before.labels[j]for j in f.axes);b=tuple(after.labels[j]for j in f.axes)
            if a!=b:x[a]-=1;x[b]+=1
        require(np.min(x)>=0 and int(x.sum())==len(fr),'invalid signed counts');changed_cells+=int(np.count_nonzero(x!=old));factors.append(Factor(f.axes,f.separator,tuple(map(int,x.ravel()))))
    m,cal=_finish(owner,generation,prior,tuple(fr),tuple(cr),tuple(factors));tr=_issue(Tracker(m,prior.fq,prior.cq,tuple(fr),tuple(cr)))
    return tr,dict(verified_unchanged=verified,changed_fit=sum(p=='fit' for p,_,_ in changed),changed_cal=sum(p=='validate'for p,_,_ in changed),changed_cells=changed_cells,cal=cal,cache_bytes=tr.cache_bytes())
