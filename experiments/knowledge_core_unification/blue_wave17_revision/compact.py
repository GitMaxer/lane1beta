"""Compact derived sufficient-statistic provenance cache, no duplicated source pins.

External exact query inventory is already held by caller. Seal its digest;
store 2-byte ternary label codes and one 32-byte exact pin digest per row.
On refresh the authoritative owner is read for every route; recover current
pins from that owner, not from a secondary fact store. Revalidation for edits
is identical to already tested source witness rules.
"""
from dataclasses import dataclass
from hashlib import sha256
import weakref
import numpy as np
from ..hkb.contract import encode,require,Query
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import Sample,_observations_on_body,_cohort,_validate_disjoint
from ..blue_wave17_junction.junction import Factor,Model,_factors
from .tracker import _source,_finish
from .oneview import _view

_ISSUED={}
def _qhash(q):return sha256(encode([sha256(v).hexdigest()for v in q])).hexdigest()
def _pin(p):return sha256(encode(p)).hexdigest()
def _code(labels):return sum(int(v)*3**i for i,v in enumerate(labels))
def _labels(code,d):return tuple((code//3**i)%3 for i in range(d))

@dataclass(frozen=True)
class Compact:
    model:Model
    fit_queries_sha:str
    cal_queries_sha:str
    fit_labels:tuple
    cal_labels:tuple
    fit_pins:tuple
    cal_pins:tuple
    def wire(self):
        return encode(dict(model=self.model.digest(),fit_queries=self.fit_queries_sha,cal_queries=self.cal_queries_sha,fit_labels=self.fit_labels,cal_labels=self.cal_labels,fit_pins=self.fit_pins,cal_pins=self.cal_pins))
    def digest(self):return sha256(self.wire()).hexdigest()
    def packed_bytes(self):return 96+34*(len(self.fit_labels)+len(self.cal_labels))

def _issue(tr):
    i=id(tr);_ISSUED[i]=(weakref.ref(tr,lambda _,i=i:_ISSUED.pop(i,None)),tr.digest());return tr

def _known(tr):
    old=_ISSUED.get(id(tr));return old is not None and old[0]() is tr and old[1]==tr.digest()

def _pack(model,fq,cq,fr,cr):
    return _issue(Compact(model,_qhash(fq),_qhash(cq),tuple(_code(r.labels)for r in fr),tuple(_code(r.labels)for r in cr),tuple(_pin(r.pins)for r in fr),tuple(_pin(r.pins)for r in cr)))

def compile(owner,model,fq,cq):
    require(type(model)is Model and model.current(owner) and model.method!='weighted_predictive_only','current unweighted qualified model');generation,scope,body=_view(owner)
    fr=_observations_on_body(body,scope,fq,model.facets,'fit');cr=_observations_on_body(body,scope,cq,model.facets,'validate');_validate_disjoint(fr,cr)
    require(_source(fr,cr)==model.source_digest and _cohort(fr,cr)==model.cohort_digest and model.current(owner),'source cohort mismatch')
    return _pack(model,fq,cq,fr,cr)

def refresh(owner,prior,fq,cq):
    require(type(owner)is ExperienceCore and type(prior)is Compact and _known(prior),'issued compact cache')
    require(type(fq)is tuple and type(cq)is tuple and _qhash(fq)==prior.fit_queries_sha and _qhash(cq)==prior.cal_queries_sha,'query inventory changed')
    generation,scope,body=_view(owner);d=len(prior.model.facets);rows=[];changed=[];verified=0
    for queries,labels,pins,part in ((fq,prior.fit_labels,prior.fit_pins,'fit'),(cq,prior.cal_labels,prior.cal_pins,'validate')):
        out=[None]*len(queries);indices=[]
        for i,(query,code,pin)in enumerate(zip(queries,labels,pins,strict=True)):
            frame=body.read(query);q=Query.parse(query)
            if frame.status!='observed' or _pin(frame.pins)!=pin:indices.append(i);continue
            # Same exact source pins, original sealed full joint observation.
            o=q.orientations[0];location=(q.scope,q.context,q.time,o.predicate,o.from_role,o.to_role);require(q.scope==scope and location==prior.model.location,'scope drift')
            out[i]=Sample(o.identity,_labels(code,d),tuple(frame.pins),tuple(sorted({p[2]for p in frame.pins})),location);verified+=1
        if indices:
            obs=_observations_on_body(body,scope,tuple(queries[i]for i in indices),prior.model.facets,part)
            for i,new in zip(indices,obs,strict=True):changed.append((part,_labels(labels[i],d),new.labels));out[i]=new
        rows.append(tuple(out))
    fr,cr=rows
    factors=[];changed_cells=0
    for f in prior.model.factors:
        x=np.array(f.counts,dtype=np.int64).reshape((3,)*len(f.axes));old=x.copy()
        for part,before,after in changed:
            if part!='fit':continue
            a=tuple(before[j]for j in f.axes);b=tuple(after[j]for j in f.axes)
            if a!=b:x[a]-=1;x[b]+=1
        require(np.min(x)>=0 and int(x.sum())==len(fr),'invalid signed counts');changed_cells+=int(np.count_nonzero(x!=old));factors.append(Factor(f.axes,f.separator,tuple(map(int,x.ravel()))))
    m,cal=_finish(owner,generation,prior,fr,cr,factors);out=_pack(m,fq,cq,fr,cr)
    return out,dict(verified_unchanged=verified,changed_fit=sum(p=='fit'for p,_,_ in changed),changed_cal=sum(p=='validate'for p,_,_ in changed),changed_cells=changed_cells,cal=cal,compact_json_bytes=len(out.wire()),compact_packed_bytes=out.packed_bytes())
