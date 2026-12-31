"""Source-attested conditional knowledge via learned disjoint hyperedges.

Unlike externally supplied alternatives or pairwise moment reads, the law is
acquired from independent observed co-occurrences. Conditional probabilities
are inferred only. No new fact owner, hidden target identity or write path.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import combinations
import math, weakref
import numpy as np
from ..hkb.contract import Query, encode, require
from ..hkb.joint import factual
from ..global_merge.experience_core import ExperienceCore

_MAX_FACETS=8
_ISSUED={}

def _seal(model):
    ident=id(model)
    _ISSUED[ident]=(weakref.ref(model,lambda _, ident=ident: _ISSUED.pop(ident,None)),model.digest())
    return model

def _current(model):
    row=_ISSUED.get(id(model))
    return row is not None and row[0]() is model and row[1]==model.digest()

@dataclass(frozen=True)
class Sample:
    entity:str
    labels:tuple
    pins:tuple
    groups:tuple
    location:tuple


def observations(core,queries,facets,partition):
    """One current owner snapshot; fail closed on ambiguous, soft or reused source."""
    require(type(core) is ExperienceCore,"typed owner")
    generation=core.digest(); scope=json.loads(core.snapshot())["payload"]["scope"]; _,body=core.views()
    result=_observations_on_body(body,scope,queries,facets,partition)
    require(core.digest()==generation,"owner changed during observation")
    return result


def _observations_on_body(body,scope,queries,facets,partition):
    """Internal source validation on one owner-authorized immutable read view.

    Callers obtain the view once, never publish its body, and check owner CAS
    before/after. Reuse shared validation without replay of the same snapshot.
    """
    require(type(queries) is tuple and 0<len(queries)<=4096,"bounded owner cohort")
    require(type(facets) is tuple and 2<=len(facets)<=_MAX_FACETS and all(type(i) is int and 0<=i<64 for i in facets) and tuple(sorted(set(facets)))==facets,"ordered unique facets")
    require(partition in ("fit","validate"),"partition")
    samples=[]; seen_groups=set();seen_entities=set();location=None
    for raw in queries:
        q=Query.parse(raw)
        require(len(q.orientations)==1,"one observed route")
        o=q.orientations[0];key=(q.scope,q.context,q.time,o.predicate,o.from_role,o.to_role)
        require(q.scope==scope,"wrong owner scope")
        if location is None:location=key
        require(key==location,"mixed scope/role/context")
        require(o.identity not in seen_entities,"independent identity")
        f=factual(body,q); require(f.evidence.status=="observed","no fact evidence")
        paired={i:p for i,_,p in f.paired.rows}; require(set(facets)<=paired.keys(),"missing/disputed facet")
        labels=[]
        for i in facets:
            p=paired[i];require(p in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),"categorical-only observed vertices")
            labels.append(p.index(1.))
        pins=tuple(f.evidence.pins); groups=tuple(sorted({p[2] for p in pins}))
        # Individually attested marginals are not a joint witness. Require
        # complete co-occurrence in the same event, seen by independent groups.
        require(len(f.evidence.events)==1,"one jointly attested event")
        forward=body.roles[o.predicate][0]==o.from_role
        complete=set()
        for p in pins:
            row=body._active[p[0]][1]; values=dict(row.after if forward else row.before)
            if all(values.get(i)==paired[i] for i in facets):complete.add(row.group)
        require(len(complete)>=body._minimum,"no independent joint co-witness")
        require(not seen_groups.intersection(groups) and all(body._active[p[0]][1].partition==partition for p in pins),"source-group or partition reuse")
        seen_groups.update(groups);seen_entities.add(o.identity)
        samples.append(Sample(o.identity,tuple(labels),pins,groups,key))
    return tuple(samples)


def _counts(x,block):
    z=x[:,block];ix=z@np.asarray([3**i for i in range(len(block)-1,-1,-1)])
    return np.bincount(ix,minlength=3**len(block)).astype(np.int64)

def _ll(count):
    p=count[count>0];return float(np.sum(p*np.log(p/count.sum())))

def learn_partition(x,maximum):
    """FIT-only exact BIC search over merges into blocks of order <= maximum.

    Three-way candidate merges directly from singletons can detect pure parity
    that is invisible to every pairwise marginal. Deterministic tie break.
    """
    require(type(maximum) is int and 1<=maximum<=x.shape[1],"bounded interaction order")
    blocks=[(i,) for i in range(x.shape[1])]; n=len(x)
    cache={}
    def score(block):
        if block not in cache:cache[block]=_ll(_counts(x,block))-.5*(3**len(block)-1)*math.log(n)
        return cache[block]
    while True:
        candidates=[]
        for k in range(2,min(maximum,len(blocks))+1):
            for selected in combinations(blocks,k):
                combined=tuple(sorted(i for b in selected for i in b))
                if len(combined)>maximum:continue
                gain=score(combined)-sum(score(b) for b in selected)
                candidates.append((gain,combined,selected))
        if not candidates:break
        gain,combined,selected=max(candidates,key=lambda v:(v[0],tuple(-i for i in v[1])))
        if gain<=0:break
        blocks=sorted([b for b in blocks if b not in selected]+[combined])
    return tuple(blocks)

@dataclass(frozen=True)
class Block:
    axes:tuple
    counts:tuple
    def array(self,alpha):
        # alpha is total symmetric Dirichlet mass, equal across architectures
        x=np.asarray(self.counts,float).reshape((3,)*len(self.axes)); return (x+alpha/x.size)/(x.sum()+alpha)

@dataclass(frozen=True)
class Model:
    owner:str
    facets:tuple
    location:tuple
    blocks:tuple
    alpha:float
    source_digest:str
    fit_rows:int
    cal_rows:int
    method:str
    cal_gain:float
    cohort_digest:str=""
    authority:str="inferred_candidate_only"
    execution_permitted:bool=False
    def digest(self):
        return sha256(encode(dict(owner=self.owner,facets=self.facets,location=self.location,blocks=[(b.axes,b.counts) for b in self.blocks],alpha=self.alpha,source=self.source_digest,fit=self.fit_rows,cal=self.cal_rows,method=self.method,gain=self.cal_gain,cohort=self.cohort_digest,authority=self.authority,execution=self.execution_permitted))).hexdigest()
    def current(self,owner):return type(owner) is ExperienceCore and _current(self) and owner.digest()==self.owner
    @property
    def structure_digest(self):
        return sha256(encode(dict(facets=self.facets,location=self.location,partition=[b.axes for b in self.blocks],alpha=self.alpha,method=self.method))).hexdigest()
    @property
    def parameters(self):return sum(len(b.counts)-1 for b in self.blocks)


def _tables(x,partition):return tuple(Block(b,tuple(map(int,_counts(x,b)))) for b in partition)
def _logprob(tables,x,alpha):
    total=np.zeros(len(x))
    for table in tables:
        p=table.array(alpha);total+=np.log(p[tuple(x[:,table.axes].T)])
    return total

def _validate_disjoint(fit,cal):
    require(not {p.entity for p in fit}&{p.entity for p in cal},"FIT/CAL identity overlap")
    require(not {g for p in fit for g in p.groups}&{g for p in cal for g in p.groups},"FIT/CAL source-group overlap")
    require(fit[0].location==cal[0].location,"CAL scope mismatch")


def _cohort(fit,cal):
    # Membership and provenance are separate from revisions and claims.
    return sha256(encode([[(r.entity,r.groups,tuple(p[0] for p in r.pins)) for r in rows] for rows in (fit,cal)])).hexdigest()

def fit(owner,fit_queries,cal_queries,facets,*,alpha=1.,max_order=3):
    """Choose on independent CAL only with positive lower score bound; never use HELD.

    Fixed FIT BIC vs matched independence; the simple per-row normal interval
    is a screening heuristic under independently sourced cases, not a proof.
    """
    require(type(alpha) in (float,int) and math.isfinite(alpha) and 0<alpha<=100,"smoothing mass")
    require(type(max_order) is int and 1<=max_order<=len(facets),"bounded max order")
    generation=owner.digest();fit=observations(owner,fit_queries,facets,"fit");cal=observations(owner,cal_queries,facets,"validate");_validate_disjoint(fit,cal)
    require(owner.digest()==generation,"owner changed across qualification"); x=np.array([p.labels for p in fit]); y=np.array([p.labels for p in cal]);require(len(x)>=24 and len(y)>=24,"insufficient independent groups")
    ind=tuple((i,) for i in range(len(facets))); candidates={"independent":ind,"pairwise":learn_partition(x,min(2,max_order)),"hypergraph":learn_partition(x,max_order),"dense":(tuple(range(len(facets))),)}
    base=_logprob(_tables(x,ind),y,alpha); panels={}
    for method,partition in candidates.items():
        tables=_tables(x,partition);diff=_logprob(tables,y,alpha)-base
        gain=float(diff.mean());lower=gain-1.96*float(diff.std(ddof=1))/math.sqrt(len(y));params=sum(len(b.counts)-1 for b in tables)
        panels[method]=dict(partition=partition,gain=gain,lower=lower,parameters=params,nll=float(-_logprob(tables,y,alpha).mean()))
    # Prefer the smallest model within the conservative uncertainty band of the best CAL-qualified score.
    valid=[k for k in panels if k=="independent" or panels[k]["lower"]>0]
    chosen=max(valid,key=lambda k:(panels[k]["gain"],-panels[k]["parameters"]))
    # Dense is a fair control, not a candidate when it fails CAL. All decisions disclosed.
    if panels[chosen]["parameters"]>panels["hypergraph"]["parameters"] and "hypergraph" in valid:
        a=_logprob(_tables(x,candidates[chosen]),y,alpha)-_logprob(_tables(x,candidates["hypergraph"]),y,alpha)
        if float(a.mean())<=1.96*float(a.std(ddof=1))/math.sqrt(len(y)):chosen="hypergraph"
    pins=sha256(encode([(p.entity,p.pins) for p in (*fit,*cal)])).hexdigest()
    models={k:_seal(Model(generation,facets,fit[0].location,_tables(x,v),float(alpha),pins,len(x),len(y),k,panels[k]["gain"],_cohort(fit,cal))) for k,v in candidates.items()}
    # Equal-count topology sham: swap one axis between two blocks, without
    # held outcomes and preserving every block size and parameter budget.
    b=list(candidates["hypergraph"])
    if len(b)>1 and any(len(z)>1 for z in b):
        i=next(i for i,z in enumerate(b) if len(z)>1);j=next(j for j in range(len(b)) if j!=i)
        u,v=b[i],b[j];b[i]=tuple(sorted((*u[1:],v[0])));b[j]=tuple(sorted((*v[1:],u[0])))
    v=tuple(sorted(b));tables=_tables(x,v);diff=_logprob(tables,y,alpha)-base
    panels["topology_sham"]=dict(partition=v,gain=float(diff.mean()),lower=float(diff.mean()-1.96*diff.std(ddof=1)/math.sqrt(len(y))),parameters=sum(len(b.counts)-1 for b in tables),nll=float(-_logprob(tables,y,alpha).mean()))
    models["topology_sham"]=_seal(Model(generation,facets,fit[0].location,tables,float(alpha),pins,len(x),len(y),"topology_sham",panels["topology_sham"]["gain"],_cohort(fit,cal)))
    require(owner.digest()==generation,"owner changed during fit")
    return models[chosen],models,panels


def predict(owner,model,cue,*,location):
    """Conditional distribution for missing facets. Unobserved cue strata refuse.

    Sparse exact contractions; unknown facet never becomes observed fact.
    """
    require(type(model) is Model and type(cue) is dict,"typed model and cue")
    if not model.current(owner):return "stale",None
    if location!=model.location:return "wrong_scope",None
    require(all(type(i) is int and i in model.facets and type(v) is int and 0<=v<3 for i,v in cue.items()),"strict categorical cue")
    result={}
    for b in model.blocks:
        observed=tuple(cue.get(model.facets[i],slice(None)) for i in b.axes)
        total=np.asarray(b.counts).reshape((3,)*len(b.axes))[observed].sum()
        if total<=0:return "unobserved_cue_stratum",None
        p=b.array(model.alpha)[observed];p=p/p.sum()
        missing=tuple(model.facets[i] for i in b.axes if model.facets[i] not in cue)
        for j,i in enumerate(missing):
            axes=tuple(k for k in range(len(missing)) if k!=j)
            result[i]=tuple(map(float,p.sum(axis=axes) if axes else p))
    require(owner.digest()==model.owner,"owner changed during prediction")
    return "inferred_candidate_only",result

def conditional_joint(owner,model,cue,targets,*,location):
    """Exact ordered multi-facet conditional (<=8 facets), not product of marginals.

    Factorization applies only between separately acquired hyperedges; within
    a hyperedge preserve the full learned dependency. Return only inference.
    """
    status,p=predict(owner,model,cue,location=location)
    if p is None:return status,None
    require(type(targets) is tuple and len(targets)>0 and len(set(targets))==len(targets) and all(type(i) is int and i in p for i in targets),"distinct unknown requested facets")
    result=np.ones((3,)*len(targets))
    for b in model.blocks:
        observed=tuple(cue.get(model.facets[i],slice(None)) for i in b.axes)
        q=b.array(model.alpha)[observed];q=q/q.sum()
        missing=tuple(model.facets[i] for i in b.axes if model.facets[i] not in cue)
        keep=tuple(i for i in targets if i in missing)
        if not keep:continue
        q=q.sum(axis=tuple(j for j,i in enumerate(missing) if i not in keep))
        kept_in_order=tuple(i for i in missing if i in keep)
        if len(keep)>1:q=q.transpose(tuple(kept_in_order.index(i) for i in keep))
        shape=tuple(3 if i in keep else 1 for i in targets)
        result*=q.reshape(shape)
    require(owner.digest()==model.owner,"owner changed during joint read")
    return status,result


def refresh_fixed(owner,prior,fit_queries,cal_queries):
    """Rebuild count M on a validated revision, retaining exact qualified topology Θ.

    This is deliberately a full source revalidation, not a cheap claimed delta.
    A lost/revoked/contradicted source or changed independent cohort refuses;
    score qualification can be lost when data changes. No hidden model writes.
    """
    require(type(prior) is Model and _current(prior),"issued prior structure required")
    generation=owner.digest()
    fit=observations(owner,fit_queries,prior.facets,"fit");cal=observations(owner,cal_queries,prior.facets,"validate");_validate_disjoint(fit,cal)
    require(fit[0].location==prior.location and _cohort(fit,cal)==prior.cohort_digest,"changed source cohort")
    x=np.array([p.labels for p in fit]);y=np.array([p.labels for p in cal]);partition=tuple(b.axes for b in prior.blocks)
    tables=_tables(x,partition);ind=_tables(x,tuple((i,) for i in range(len(prior.facets))))
    diff=_logprob(tables,y,prior.alpha)-_logprob(ind,y,prior.alpha)
    gain=float(diff.mean());lower=gain-1.96*float(diff.std(ddof=1))/math.sqrt(len(y))
    require(prior.method=="independent" or lower>0,"fixed structure no longer qualified")
    pins=sha256(encode([(p.entity,p.pins) for p in (*fit,*cal)])).hexdigest()
    result=Model(generation,prior.facets,prior.location,tables,prior.alpha,pins,len(x),len(y),prior.method,gain,prior.cohort_digest)
    require(result.structure_digest==prior.structure_digest and owner.digest()==generation,"fixed structure or owner changed")
    return _seal(result)
