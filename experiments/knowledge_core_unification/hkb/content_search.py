"""Bounded content-addressed navigation over HKB's distributed pages.

Unlike exact addressed factual reads, the caller supplies NO entity identity.
The query is an independently observed typed cue; this scans only compatible
bound pages, joint-unbinds each once, and ranks by local geometry/coverage.
Returned opaque addresses are candidates, never fact authority. No second
flat prototype store. Equal-information flat scans are an explicit comparator.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
import numpy as np
from ..microfield.geometry import VERTICES
from .contract import encode,name,integer,require
from .lattice import Field
from .superposition import Memory

@dataclass(frozen=True)
class Hit:
    address: tuple
    distance: float
    coverage: float
    support: int
    proof: str

@dataclass(frozen=True)
class Search:
    status: str
    generation: str
    cue_sha: str
    hits: tuple=()
    candidate: tuple | None=None
    eligible: int=0
    decoded_pages: int=0
    tied: int=0
    execution_permitted: bool=field(default=False, init=False)

def distance(cue,stored,level_weight=.5):
    """Mean paired geometric distance + missing-facet cost, normalized."""
    rows={i:(l,p) for i,l,p in stored.rows}
    scores=[]
    for i,lev,p in cue.rows:
        if i not in rows:continue
        other,q=rows[i]
        diff=(np.asarray(p)-q)@VERTICES
        scores.append((1.-level_weight)*float(diff@diff)/3. + level_weight*((lev-other)/63.)**2)
    if not scores:return None,0.,0
    coverage=len(scores)/len(cue.rows)
    return float(np.mean(scores)+1.-coverage),coverage,len(scores)

def search(memory,location,predicate,from_role,to_role,cue,*,top_k=4,max_pages=64,
           min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
    require(type(memory) is Memory and type(cue) is Field,"typed distributed memory/cue")
    scope,context,time=location
    location=(name(scope),name(context),integer(time))
    predicate,from_role,to_role=map(name,(predicate,from_role,to_role))
    require(type(top_k) is int and 1<=top_k<=16 and type(max_pages) is int and 1<=max_pages<=256,
            "bounded search budget")
    require(all(type(v) in (float,int) and np.isfinite(v) and 0<=v<=1
                for v in (min_coverage,min_margin,max_score,level_weight)),"bounded metric policy")
    # Field is normally immutable, freeze any caller-provided list rows before
    # deriving the query pin and entering page iteration.
    cue=Field(tuple((i,level,tuple(p)) for i,level,p in cue.rows))
    pin=sha256(encode([location,predicate,from_role,to_role,cue.rows])).hexdigest()
    def finish(status,**kw):return Search(status,memory.generation,pin,**kw)
    if not memory.current():return finish("stale")
    if not memory.content_current():return finish("interference")
    if not cue.rows:return finish("unknown_cue")
    roles=memory.owner.roles.get(predicate)
    if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in memory.predicates:
        return finish("unknown_schema")
    prefix=(*location,predicate,from_role)
    pages=[]
    for page in memory.pages:
        slots=[s for s in page.slots if s.key[:5]==prefix and s.key[6]==to_role and s.mask&cue.mask]
        if slots:
            pages.append((page,slots))
            if len(pages)>max_pages:return finish("budget")
    hits=[]
    for page,slots in pages:
        recovered=page.unbind(memory.seed)
        if recovered is None:return finish("interference")
        for slot in slots:
            score,coverage,n=distance(cue,recovered[slot.key],level_weight)
            if coverage>=min_coverage and score is not None:
                hits.append(Hit(slot.key,score,coverage,n,slot.proof))
    if not memory.current():return finish("stale")
    hits=tuple(sorted(hits,key=lambda h:(h.distance,-h.coverage,h.address)))
    if not hits:return finish("unknown",decoded_pages=len(pages))
    best=hits[0];ties=sum(x.distance-best.distance<=max(min_margin,1e-8) for x in hits)
    status=("distance_abstain" if best.distance>max_score else "ambiguous" if ties>1 else "candidate_only")
    return finish(status,hits=hits[:top_k],candidate=best.address if status=="candidate_only" else None,
                  eligible=len(hits),decoded_pages=len(pages),tied=ties)
