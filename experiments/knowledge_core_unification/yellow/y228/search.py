"""Y227 candidate pages + exact stock refinement on Wave15A sealed HKB.

This adapts the existing coverage lower bound and exact public Search contract.
No target identity, no cached content, no factual authority.
"""
from dataclasses import dataclass
from hashlib import sha256
from heapq import nsmallest
import numpy as np
import zlib
from experiments.knowledge_core_unification.hkb.contract import encode,name,integer,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import Hit,Search,distance
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory,_page_digest
from experiments.knowledge_core_unification.hkb.superposition import TOL
from ..y227.exact_gram import GramPlan


def score_bound(width):
    require(width in (256,512),'width')
    delta=33*1.5*TOL*np.sqrt(width)+1e-10
    return float(10*delta+1e-10)


@dataclass(frozen=True)
class Receipt:
    result: Search
    planned_pages:int
    exact_pages:int
    refined_pages:int
    considered_pages:int
    pruned_pages:int
    rejected_plans:int
    score_error_bound:float


def compile_plans(seal,mode='triangle'):
    require(type(seal) is SealedMemory,'sealed generation')
    m=seal.memory
    require(m.current() and m.content_current(),'current memory')
    return tuple(GramPlan.compile(m,p,mode) for p in m.pages)


def search(seal,plans,location,predicate,from_role,to_role,cue,*,top_k=4,max_pages=64,
           min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
    require(type(seal) is SealedMemory and type(cue) is Field and type(plans) is tuple,'typed sealed memory/plan/cue')
    m=seal.memory;scope,context,t=location;location=(name(scope),name(context),integer(t))
    predicate,from_role,to_role=map(name,(predicate,from_role,to_role))
    require(type(top_k) is int and 1<=top_k<=16 and type(max_pages) is int and 1<=max_pages<=256,'bounded search budget')
    require(all(type(v) in (float,int) and np.isfinite(v) and 0<=v<=1 for v in (min_coverage,min_margin,max_score,level_weight)),'bounded metric policy')
    require(len(plans)==len(m.pages),'one optional plan per page')
    cue=Field(tuple((i,level,tuple(p)) for i,level,p in cue.rows))
    pin=sha256(encode([location,predicate,from_role,to_role,cue.rows])).hexdigest()
    considered=planned=exact=refined=rejected=visited=0;E=score_bound(m.width)
    def finish(status,**kw):
        return Receipt(Search(status,m.generation,pin,**kw),planned,exact,refined,considered,
                       considered-visited if status in ('unknown','distance_abstain','ambiguous','candidate_only') else 0,rejected,E)
    if not m.current():return finish('stale')
    if (m.pages is not seal._pages or m.epoch!=seal._epoch or m.generation!=seal._generation or
        m.owner._owner.namespace!=seal._namespace or not m.content_current()):return finish('interference')
    if not cue.rows:return finish('unknown_cue')
    roles=m.owner.roles.get(predicate)
    if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in m.predicates:return finish('unknown_schema')
    prefix=(*location,predicate,from_role);pages=[];eligible=0;ncue=len(cue.rows);mask=cue.mask
    for ordinal,page in enumerate(m.pages):
        slots=[];overlap=False;lower=1.
        for slot in page.slots:
            if slot.key[:5]!=prefix or slot.key[6]!=to_role:continue
            n=(slot.mask&mask).bit_count()
            if not n:continue
            overlap=True;c=n/ncue
            if c>=min_coverage:slots.append(slot);lower=min(lower,1.-c)
        if overlap:
            considered+=1
            if considered>max_pages:return finish('budget')
        if slots:eligible+=len(slots);pages.append((lower,ordinal,page,tuple(slots)))
    # Each hit carries the actual conservative absolute score interval and its page ID.
    candidates=[];approx_pages={};margin=max(min_margin,1e-8)
    def upper_cut():
        if len(candidates)<top_k:return float('inf')
        upper=nsmallest(top_k,(h.distance+e for h,e,_ in candidates))
        return max(upper[-1],upper[0]+margin)
    def hits_for(fields,slots,ordinal,e):
        out=[]
        for slot in slots:
            score,coverage,n=distance(cue,fields[slot.key],level_weight)
            if score is None or coverage<min_coverage:return None
            out.append((Hit(slot.key,score,coverage,n,slot.proof),e,ordinal))
        return out
    for lower,ordinal,page,slots in sorted(pages,key=lambda row:(row[0],row[1])):
        if lower>upper_cut()+1e-12:break
        digest,layout=seal._proofs[ordinal]
        if _page_digest(page)!=digest:return finish('interference')
        plan=plans[ordinal];fields=None;e=0.;visited+=1
        if (type(plan) is GramPlan and plan.layout==layout and plan.keys==tuple(s.key for s in page.slots) and
            plan.digest==plan.fingerprint() and plan.condition<32):
            try:fields=plan._decode(m,page)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,RuntimeError,zlib.error):fields=None
            if fields is not None:e=E;planned+=1;approx_pages[ordinal]=(page,slots)
        if fields is None:
            if plan is not None:rejected+=1
            fields=page.unbind(m.seed);exact+=1
            if fields is None:return finish('interference')
        h=hits_for(fields,slots,ordinal,e)
        if h is None:return finish('interference')
        candidates.extend(h)
    if not m.current():return finish('stale')
    if not candidates:return finish('unknown',decoded_pages=visited)
    cutoff=upper_cut()
    # Any page possibly contributing to top-k or a best-margin tie is recomputed.
    needed={ordinal for h,e,ordinal in candidates if e and h.distance-e<=cutoff+1e-12}
    final=[h for h,e,ordinal in candidates if not e]
    for ordinal in sorted(needed):
        page,slots=approx_pages[ordinal]
        if _page_digest(page)!=seal._proofs[ordinal][0]:return finish('interference')
        fields=page.unbind(m.seed);exact+=1;refined+=1
        if fields is None:return finish('interference')
        h=hits_for(fields,slots,ordinal,0.)
        if h is None:return finish('interference')
        final.extend(x[0] for x in h)
    if not m.current():return finish('stale')
    final=tuple(sorted(final,key=lambda h:(h.distance,-h.coverage,h.address)))
    if not final:return finish('interference')
    best=final[0];ties=sum(x.distance-best.distance<=margin for x in final)
    status='distance_abstain' if best.distance>max_score else 'ambiguous' if ties>1 else 'candidate_only'
    return finish(status,hits=final[:top_k],candidate=best.address if status=='candidate_only' else None,eligible=eligible,decoded_pages=visited,tied=ties)
