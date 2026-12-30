"""Exact coverage lower bound for sealed HKB content search.

No flat payload or hidden identity. Full generation checked, all geometry
qualified at sealing. Decoded pages retain original SVD and metric.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from heapq import nsmallest
import numpy as np
from .content_search import Hit,Search,distance
from .contract import encode,name,integer,require
from .lattice import Field
from .sealed_read import SealedMemory

@dataclass(frozen=True)
class BoundedSearch:
    result: Search
    considered_pages: int
    pruned_pages: int

def bounded_search(seal,location,predicate,from_role,to_role,cue,*,top_k=4,max_pages=64,
                   min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
    require(type(seal) is SealedMemory and type(cue) is Field,"typed sealed memory/cue")
    memory=seal.memory
    scope,context,time=location
    location=(name(scope),name(context),integer(time))
    predicate,from_role,to_role=map(name,(predicate,from_role,to_role))
    require(type(top_k) is int and 1<=top_k<=16 and type(max_pages) is int and 1<=max_pages<=256,
            "bounded search budget")
    require(all(type(v) in (float,int) and np.isfinite(v) and 0<=v<=1
                for v in (min_coverage,min_margin,max_score,level_weight)),"bounded metric policy")
    cue=Field(tuple((i,level,tuple(p)) for i,level,p in cue.rows))
    pin=sha256(encode([location,predicate,from_role,to_role,cue.rows])).hexdigest()
    considered=decoded=0
    def finish(status,**kw):
        return BoundedSearch(Search(status,memory.generation,pin,**kw),considered,
                             considered-decoded if status in ("unknown","distance_abstain","ambiguous","candidate_only") else 0)
    if not memory.current():return finish("stale")
    if (memory.pages is not seal._pages or memory.epoch!=seal._epoch
            or memory.generation!=seal._generation
            or memory.owner._owner.namespace!=seal._namespace
            or not memory.content_current()):
        return finish("interference")
    if not cue.rows:return finish("unknown_cue")
    roles=memory.owner.roles.get(predicate)
    if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in memory.predicates:
        return finish("unknown_schema")
    prefix=(*location,predicate,from_role)
    pages=[];eligible=0;ncue=len(cue.rows);mask=cue.mask
    for ordinal,page in enumerate(memory.pages):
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
    # Strict lower-bound cutoff preserves ties, including address sort order.
    for lower,_,page,slots in sorted(pages,key=lambda row:(row[0],row[1])):
        if len(hits)>=top_k:
            best=nsmallest(top_k,hits,key=key)
            cutoff=max(best[-1].distance,best[0].distance+margin)
            if lower>cutoff+1e-12:break
        recovered=page.unbind(memory.seed)
        if recovered is None:return finish("interference")
        decoded+=1
        for slot in slots:
            score,coverage,n=distance(cue,recovered[slot.key],level_weight)
            if score is None or coverage<min_coverage:return finish("interference")
            hits.append(Hit(slot.key,score,coverage,n,slot.proof))
    if not memory.current():return finish("stale")
    hits=tuple(sorted(hits,key=key))
    if not hits:return finish("unknown",decoded_pages=decoded)
    best=hits[0];ties=sum(x.distance-best.distance<=margin for x in hits)
    status=("distance_abstain" if best.distance>max_score else
            "ambiguous" if ties>1 else "candidate_only")
    return finish(status,hits=hits[:top_k],candidate=best.address if status=="candidate_only" else None,
                  eligible=eligible,decoded_pages=decoded,tied=ties)
