"""Exact top-k/tie-safe SVD rank with optional compact geometry screen.

This is a research composite of Wave15A content_bound and Purple P105.
No approximate score is returned. Page plans contain no field values.
"""
from dataclasses import dataclass
from hashlib import sha256
from heapq import nsmallest
from math import sqrt
import numpy as np
from ..hkb.content_search import Hit,Search,distance
from ..hkb.contract import encode,name,integer,require
from ..hkb.lattice import Field
from ..hkb.readplan import _layout
from ..hkb.sealed_read import SealedMemory
from ..hkb.superposition import LIMIT,TOL
from ..purple_vsa2_pageplan_p105.pageplan import PagePlan


def score_error(width):
    """Conservative factor-vs-SVD distance uncertainty for admitted pages.

    ||x_f-x_s||_2 <= 2 sqrt(D) TOL * LIMIT because each column norm
    is one, condition <= LIMIT and both residual inf norms <= TOL.
    Per-triad L1 <= sqrt(3) times that. Clipping and unit-sum
    renormalization increase this by at most 2/(1-4*TOL), plus
    the negligible 1e-13 clipping threshold. Triangle vertices
    have unit norm; squared distance /3 is Lipschitz <= 2*sqrt(3)/3.
    Ordinals must round to the same integer since 63*bound < .5.
    The constant 8 below is a loose upper bound plus rounding allowance.
    """
    require(width in (256,512),"qualified width")
    return 8*sqrt(3)*sqrt(width)*TOL*LIMIT/(1-4*TOL)+1e-10


@dataclass(frozen=True)
class FactorIndex:
    plans: tuple

    @classmethod
    def compile(cls,seal,previous=None):
        require(type(seal) is SealedMemory,"sealed memory")
        old=dict(previous.plans) if type(previous) is FactorIndex else {}
        m=seal.memory
        rows=[]
        for page in m.pages:
            layout=_layout(m,page)
            p=old.get(layout)
            if p is None or not p.content_current():
                p=PagePlan.compile(m,page.slots[0].key)
            rows.append((layout,p))
        require(m.current(),"stale generation")
        return cls(tuple(rows))

    def nbytes(self):
        return sum(len(k)+v.nbytes() for k,v in self.plans)


@dataclass(frozen=True)
class FactorSearch:
    result: Search
    considered_pages: int
    factor_pages: int
    geometry_pruned: int
    metadata_pruned: int


def search(seal,index,location,predicate,from_role,to_role,cue,*,top_k=4,max_pages=64,
           min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5,solver="numpy"):
    require(type(seal) is SealedMemory and type(index) is FactorIndex and type(cue) is Field,
            "typed sealed M, compiled layout and cue")
    m=seal.memory
    scope,context,time=location
    location=(name(scope),name(context),integer(time))
    predicate,from_role,to_role=map(name,(predicate,from_role,to_role))
    require(type(top_k) is int and 1<=top_k<=16 and type(max_pages) is int and 1<=max_pages<=256,
            "bounded search budget")
    require(all(type(v) in (float,int) and np.isfinite(v) and 0<=v<=1
                for v in (min_coverage,min_margin,max_score,level_weight)),"bounded metric policy")
    cue=Field(tuple((i,level,tuple(p)) for i,level,p in cue.rows))
    pin=sha256(encode([location,predicate,from_role,to_role,cue.rows])).hexdigest()
    considered=decoded=factored=screened=metadata=0
    def finish(status,**kw):
        return FactorSearch(Search(status,m.generation,pin,**kw),considered,factored,screened,metadata)
    if not m.current():return finish("stale")
    if (m.pages is not seal._pages or m.epoch!=seal._epoch or m.generation!=seal._generation
            or m.owner._owner.namespace!=seal._namespace or not m.content_current()):
        return finish("interference")
    if not cue.rows:return finish("unknown_cue")
    roles=m.owner.roles.get(predicate)
    if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in m.predicates:
        return finish("unknown_schema")
    prefix=(*location,predicate,from_role)
    pages=[];eligible=0;ncue=len(cue.rows);mask=cue.mask
    for ordinal,page in enumerate(m.pages):
        slots=[];overlap=False;bound=1.
        for slot in page.slots:
            if slot.key[:5]!=prefix or slot.key[6]!=to_role:continue
            n=(slot.mask&mask).bit_count()
            if not n:continue
            overlap=True;coverage=n/ncue
            if coverage>=min_coverage:
                slots.append(slot);bound=min(bound,1.-coverage)
        if overlap:
            considered+=1
            if considered>max_pages:return finish("budget")
        if slots:
            eligible+=len(slots);pages.append((bound,ordinal,page,slots))
    hits=[];margin=max(min_margin,1e-8)
    key=lambda h:(h.distance,-h.coverage,h.address)
    plans=dict(index.plans)
    error=score_error(m.width)
    for lower,_,page,slots in sorted(pages,key=lambda row:(row[0],row[1])):
        cutoff=None
        if len(hits)>=top_k:
            best=nsmallest(top_k,hits,key=key)
            cutoff=max(best[-1].distance,best[0].distance+margin)
            if lower>cutoff+1e-12:
                metadata+=1
                continue
        # The factor is only a screen after exact cutoff exists. A bad plan
        # cannot certify a skip. The exact SVD path remains the fallback.
        if cutoff is not None:
            plan=plans.get(_layout(m,page))
            if type(plan) is PagePlan:
                status,rows=plan.recover_all(m,slots[0].key,solver=solver)
                if status=="stale":return finish("stale")
                if status=="recovered":
                    factored+=1
                    scores=[distance(cue,rows[s.key],level_weight)[0] for s in slots]
                    if all(v is not None and v-error>cutoff+1e-12 for v in scores):
                        screened+=1
                        continue
        recovered=page.unbind(m.seed)
        if recovered is None:return finish("interference")
        decoded+=1
        for slot in slots:
            score,coverage,n=distance(cue,recovered[slot.key],level_weight)
            if score is None or coverage<min_coverage:return finish("interference")
            hits.append(Hit(slot.key,score,coverage,n,slot.proof))
    if not m.current():return finish("stale")
    hits=tuple(sorted(hits,key=key))
    if not hits:return finish("unknown",decoded_pages=decoded)
    best=hits[0];ties=sum(x.distance-best.distance<=margin for x in hits)
    status=("distance_abstain" if best.distance>max_score else
            "ambiguous" if ties>1 else "candidate_only")
    return finish(status,hits=hits[:top_k],candidate=best.address if status=="candidate_only" else None,
                  eligible=eligible,decoded_pages=decoded,tied=ties)
