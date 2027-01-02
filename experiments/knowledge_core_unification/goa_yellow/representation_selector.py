"""Conservative exact pair/group representation selection on one inventory.

No hidden pair-density lookup or second HKB preflight read. Preflight
counts bound occupied pairs; select grouped+mandatory independent compact
audit only if its worst-case declared cost beats both incremental
reference and fixed pair lower bound. Otherwise actual pair classification
from the same current local inventory. No native/factual promotion.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    from .operators import CompatibilityGraph
    from .grouped_fact_masks import (_Meter,_Budget,_Refuse,_pin,_sorted_ids,_read,_sort_masks,
              GroupCertificate,GroupedFactGraph,GroupAuditReceipt,verify_group_certificate)
    from .constructor_selector import (constructor_choices,SELECTOR_FEE,
              build_selected_from_explicit_pairs,build_selected_from_masks)
except ImportError:
    from operators import CompatibilityGraph
    from grouped_fact_masks import (_Meter,_Budget,_Refuse,_pin,_sorted_ids,_read,_sort_masks,
              GroupCertificate,GroupedFactGraph,GroupAuditReceipt,verify_group_certificate)
    from constructor_selector import (constructor_choices,SELECTOR_FEE,
              build_selected_from_explicit_pairs,build_selected_from_masks)

DECISION_FEE=256


@dataclass(frozen=True)
class InventoryPairReceipt:
    """Actual current classified pair, emitted only on reference path."""
    left: str
    right: str
    relation: str


@dataclass(frozen=True)
class RepresentationDecision:
    route: str
    reason: str
    positive_lower: int
    positive_upper: int
    forbidden_exact: int
    occupied_lower: int
    occupied_upper: int
    preflight_work: int
    grouped_assembly_work: int
    audit_lower: int
    audit_upper: int
    grouped_lower: int
    grouped_upper: int
    pair_lower: int
    pair_upper: int
    fixed_pair_lower: int


@dataclass(frozen=True)
class RepresentationResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    status: str
    reason: str
    graph: CompatibilityGraph|None
    decision: RepresentationDecision|None
    grouped: GroupedFactGraph|None
    pair_receipts: tuple[InventoryPairReceipt,...]
    group_audit: GroupAuditReceipt|None
    preflight_work: int
    route_work: int
    build_work: int
    audit_work: int
    budget: int

    @property
    def work(self):
        return self.preflight_work+self.route_work+self.build_work+self.audit_work

    @property
    def ok(self):return self.status=="built" and self.graph is not None


def _L(n):return max(1,n.bit_length())


def _sort_charge(n,w,width=1):
    return 2+n+n*_L(n)+width*w*n*_L(n)


def _build_charge(n,E,w,explicit):
    """Exact chosen constructor schedule and shared builder ingestion charge."""
    O,V=constructor_choices(n,2*E)
    ingestion=(11+8*n+E*(11+8*w)) if explicit else (9+n*(12+6*w))
    return ingestion+SELECTOR_FEE+min(O,V)


def _group_assembly_charge(n,nf,gp,gf,gs,gi,gj,w):
    # Stored tags reused, no record read or tag recomputation.
    return (n*(9+5*w)+nf*(2+w)+n*(8+11*w)+2+2*n+
            _sort_charge(gp,w)+_sort_charge(gf,w)+_sort_charge(gs,w)+
            3*gi+_sort_charge(gj,w,2)+10+4)


def _audit_interval(n,nf,gp,gf,gs,gi,go,gj,matched_members,w):
    # Exact fixed charges of independent compact verifier, except sorted
    # incoming/outgoing merge iteration count. Upper <= gi+go.
    cost=8+8+(3+4*n+n*(2+_L(n)))+(3+n)+18*n
    for length in (n,nf,n,n,n):
        cost+=2+length*(2+_L(length))+length*(3+2*w)+2
    for count in (gp,gf,gs):
        cost+=1+count+_sort_charge(count,w)
    cost+=_sort_charge(gj,w,2)
    cost+=12+(gp+gf+gs+gj)*(3+2*w)
    cost+=4+4*n+(gp+gf+gs)+(2*n+nf)*(2+3*w)
    cost+=2*gj+matched_members*(2+4*w)
    cost+=n*(4+9*w)+8
    return cost,cost+4*(gi+go)


def _pair_relation(a,ra,b,rb):
    # Same root priority; records/roles already read and validated once.
    if a.subject==b.subject and a.role==b.role:
        if a.obj==b.obj:return "same_proposition"
        if ra.functional:return "functional_conflict"
    if a.source==b.source:
        if ((a.obj==b.subject and ra.target==rb.domain) or
                (b.obj==a.subject and rb.target==ra.domain)):
            return "coobserved_typed_join"
        if a.subject==b.subject:return "coobserved_subject"
    return "unknown"


def select_fact_representation(world,*,keys:tuple[str,...],owner:str,generation:str,
                               scope:str,scope_version:str,budget:int)->RepresentationResult:
    """Current bounded key inventory only, not a closed query-view claim."""
    n=len(keys) if type(keys) is tuple else 0
    m=_Meter(budget,n)
    decision=None;pre=0;route_start=None;route_work=0;build_work=0;audit_work=0;audit=None
    def finish(status,reason,graph=None,grouped=None,receipts=()):
        # No executable graph/certificate/partial receipts after failure.
        if status!="built":graph=grouped=None;receipts=()
        return RepresentationResult(owner,generation,scope,scope_version,status,reason,graph,decision,grouped,receipts,audit,
                                    pre,route_work,build_work,audit_work,budget)
    try:
        _pin(world,owner,generation,scope,scope_version,m)
        ids=_sorted_ids(keys,m);n=len(ids)
        # Counts only; no pair enumeration, graph rows or hidden density.
        P={};FP={};F={};S={};SP={};SF={};SFP={};I={};O={}
        inventory=[];nf=0;selfjoins=0
        def add(table,tag):
            m.pay(2);table[tag]=table.get(tag,0)+1
        for key in ids:
            a,r=_read(world,key,scope,m)
            m.pay(9)
            p=(a.subject,a.role,a.obj);f=(a.subject,a.role) if r.functional else None
            s=(a.source,a.subject);incoming=(a.source,a.obj,r.target);outgoing=(a.source,a.subject,r.domain)
            add(P,p);add(S,s);add(SP,(a.source,)+p)
            add(I,incoming);add(O,outgoing)
            if f is not None:
                nf+=1;add(F,f);add(FP,p);add(SF,(a.source,)+f);add(SFP,(a.source,)+p)
            if incoming==outgoing:selfjoins+=1
            inventory.append((a,r,p,f,s,incoming,outgoing))
        def paircount(table):
            total=0
            for count in table.values():
                m.pay(3);total+=count*(count-1)//2
            return total
        prop=paircount(P);forbidden=paircount(F)-paircount(FP)
        shared=paircount(S)-(paircount(SF)-paircount(SFP))
        PS=prop+shared-paircount(SP)
        J=-selfjoins;gj=0;matched=0
        for key,count in I.items():
            m.pay(4)
            other=O.get(key,0)
            if other:J+=count*other;gj+=1;matched+=count+other
        # Fixed conservative decision/calculation fee covers all constant
        # arithmetic, four selector schedule comparisons, interval formulas.
        m.pay(DECISION_FEE)
        pairs=n*(n-1)//2;w=m.words
        lo=max(0,PS,(J+1)//2-forbidden)
        hi=min(pairs-forbidden,PS+J)
        m.need(0<=lo<=hi<=pairs-forbidden,"count_bound_invariant")
        elo=forbidden+lo;ehi=forbidden+hi
        ga=_group_assembly_charge(n,nf,len(P),len(F),len(S),len(I),gj,w)
        alo,ahi=_audit_interval(n,nf,len(P),len(F),len(S),len(I),len(O),gj,matched,w)
        gl=ga+_build_charge(n,elo,w,False)+alo
        gu=ga+_build_charge(n,ehi,w,False)+ahi
        # Stored-inventory reference pair classification: same one unit
        # per classified pair as root; extra explicit tuple materialization
        # and final generation check charged instead of hidden.
        pl=pairs+(3+pairs+elo)+4+_build_charge(n,elo,w,True)
        pu=pairs+(3+pairs+ehi)+4+_build_charge(n,ehi,w,True)
        fixed_pair_lower=n+pairs+_build_charge(n,elo,w,True)
        pre=m.work
        if gu<pl and pre+gu<fixed_pair_lower:
            route="grouped";reason="guaranteed_grouped"
        elif pu<=gl:
            route="pair";reason="guaranteed_pair"
        else:
            route="pair";reason="abstain_reference"
        decision=RepresentationDecision(route,reason,lo,hi,forbidden,elo,ehi,pre,
                            ga,alo,ahi,gl,gu,pl,pu,fixed_pair_lower)
        route_start=m.work
        if route=="grouped":
            # Build exact masks from existing local tags; no HKB reread
            # here. Independent compact audit later rereads explicitly.
            PM={};FM={};SM={};IM={};OM={}
            for i,(_,_,p,f,s,incoming,outgoing) in enumerate(inventory):
                m.pay(1,1);bit=1<<i
                for table,key in ((PM,p),(SM,s),(IM,incoming),(OM,outgoing)):
                    m.pay(2,1);table[key]=table.get(key,0)|bit
                if f is not None:
                    m.pay(2,1);FM[f]=FM.get(f,0)|bit
            rows=[];forbid=[]
            for i,(_,_,p,f,s,incoming,outgoing) in enumerate(inventory):
                m.pay(8,11)
                prop_mask=PM[p]
                hard=FM[f]&~prop_mask if f is not None else 0
                rows.append((prop_mask|SM[s]|OM.get(incoming,0)|IM.get(outgoing,0))&~hard&~(1<<i))
                forbid.append(hard)
            m.pay(2+2*n);rr,ff=tuple(rows),tuple(forbid)
            pp=_sort_masks(PM.values(),m);fs=_sort_masks(FM.values(),m);ss=_sort_masks(SM.values(),m)
            joins=[]
            for key,mask in IM.items():
                m.pay(3)
                other=OM.get(key,0)
                if other:joins.append((mask,other))
            jj=_sort_masks(joins,m,width=2)
            m.pay(10);cert=GroupCertificate(owner,generation,scope,scope_version,ids,pp,fs,ss,jj,False)
            m.pay(4) # end pin
            route_work=m.work-route_start
            if route_work!=ga:raise AssertionError("group assembly schedule disagreement")
            build=build_selected_from_masks(ids,rr,ff,budget=budget-m.work)
            build_work=build.work
            if not build.ok:return finish(build.status,"constructor:"+build.reason)
            if world.version!=generation or world.scope_versions.get(scope)!=scope_version:
                raise _Refuse("changed_during_build")
            grouped=GroupedFactGraph("built","selected_exact_group_masks",build.graph,cert,
                                      route_work,build,budget-pre)
            audit=verify_group_certificate(world,grouped,owner=owner,budget=budget-m.work-build_work)
            audit_work=audit.work
            if not audit.ok:return finish(audit.status,"group_audit:"+audit.reason)
            if not alo<=audit_work<=ahi:raise AssertionError("audit schedule outside interval")
            actual=route_work+build_work+audit_work
            if not gl<=actual<=gu or pre+actual>=fixed_pair_lower:
                raise AssertionError("group selection guarantee broken")
            return finish("built","guaranteed_grouped",build.graph,grouped)
        # Reference path: actual classification from existing current local
        # inventory, no HKB reread. Never fabricate pair receipts from masks.
        ef=[];ff=[];receipts=[]
        for i,(a,ra,*_) in enumerate(inventory):
            for j in range(i+1,n):
                m.pay(1)
                b,rb,*_=inventory[j]
                rel=_pair_relation(a,ra,b,rb)
                receipts.append(InventoryPairReceipt(ids[i],ids[j],rel))
                if rel=="functional_conflict":ff.append((ids[i],ids[j]))
                elif rel!="unknown":ef.append((ids[i],ids[j]))
        m.pay(3+len(receipts)+len(ef)+len(ff))
        e,f,rec=tuple(ef),tuple(ff),tuple(receipts)
        m.pay(4)
        route_work=m.work-route_start
        occupied=len(e)+len(f)
        if not elo<=occupied<=ehi or len(f)!=forbidden:raise AssertionError("pair bound wrong")
        build=build_selected_from_explicit_pairs(ids,e,f,budget=budget-m.work)
        build_work=build.work
        if not build.ok:return finish(build.status,"constructor:"+build.reason)
        if world.version!=generation or world.scope_versions.get(scope)!=scope_version:
            raise _Refuse("changed_during_build")
        if not pl<=route_work+build_work<=pu:raise AssertionError("pair charge outside interval")
        return finish("built",reason,build.graph,None,rec)
    except _Budget:
        if route_start is None:pre=m.work
        else:route_work=m.work-route_start
        return finish("budget_exhausted","preflight_or_route_budget")
    except _Refuse as exc:
        if route_start is None:pre=m.work
        else:route_work=m.work-route_start
        return finish("refused",str(exc))
