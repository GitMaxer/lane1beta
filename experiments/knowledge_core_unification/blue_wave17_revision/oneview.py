"""One canonical immutable owner view for exact rebuild and delta.

No dependency on unsafe externally supplied cached body; use ExperienceCore's
public cloned read view once per operation, verify same generation at end.
Both strong rebuild and delta receive this optimization.
"""
import json
import numpy as np
from ..hkb.contract import require
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body
from ..blue_wave17_junction.junction import Factor,_factors
from .tracker import Tracker,_known,_finish,_issue

def _view(owner):
    require(type(owner)is ExperienceCore,'typed owner')
    generation=owner.digest();scope=json.loads(owner.snapshot())['payload']['scope'];_,body=owner.views();require(owner.digest()==generation,'owner changed during view');return generation,scope,body

def rebuild(owner,prior):
    require(type(prior)is Tracker and _known(prior),'issued tracker');generation,scope,body=_view(owner)
    fr=_observations_on_body(body,scope,prior.fq,prior.model.facets,'fit');cr=_observations_on_body(body,scope,prior.cq,prior.model.facets,'validate');x=np.array([p.labels for p in fr]);factors=_factors(x,tuple((f.axes,f.separator)for f in prior.model.factors));m,cal=_finish(owner,generation,prior,fr,cr,factors)
    return _issue(Tracker(m,prior.fq,prior.cq,fr,cr)),cal

def refresh(owner,prior):
    require(type(prior)is Tracker and _known(prior),'issued tracker');generation,scope,body=_view(owner);fr=list(prior.fit_rows);cr=list(prior.cal_rows);changed=[];verified=0
    for queries,old,part in ((prior.fq,fr,'fit'),(prior.cq,cr,'validate')):
        indices=[]
        for i,(q,r)in enumerate(zip(queries,old,strict=True)):
            frame=body.read(q)
            if frame.status!='observed' or tuple(frame.pins)!=r.pins:indices.append(i)
            else:verified+=1
        if indices:
            observed=_observations_on_body(body,scope,tuple(queries[i]for i in indices),prior.model.facets,part)
            for i,new in zip(indices,observed,strict=True):changed.append((part,old[i],new));old[i]=new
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
