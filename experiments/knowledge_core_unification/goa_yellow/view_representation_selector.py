"""Shape-gated exact representation selection from verified local EdgeRefs.

Public call authenticates current complete GraphView itself, once. No
external forged verification boolean, no stale/cross-view reuse. Reuses
verified EdgeRefs + current schema in same trusted call, not a second HKB
records inventory scan. Grouped path still requires independent current-
record compact group audit. Structural only, no factual/native permission.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

try:
    from .grouped_fact_masks import (_Meter,_Budget,_Refuse,_pin,_sort_masks,
                  GroupCertificate,GroupedFactGraph,verify_group_certificate)
    from .constructor_selector import build_selected_from_explicit_pairs,build_selected_from_masks
    from .representation_selector import (RepresentationResult,RepresentationDecision,InventoryPairReceipt,
          _L,_build_charge,_group_assembly_charge,_audit_interval,DECISION_FEE)
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import (_Meter,_Budget,_Refuse,_pin,_sort_masks,
                  GroupCertificate,GroupedFactGraph,verify_group_certificate)
    from constructor_selector import build_selected_from_explicit_pairs,build_selected_from_masks
    from representation_selector import (RepresentationResult,RepresentationDecision,InventoryPairReceipt,
          _L,_build_charge,_group_assembly_charge,_audit_interval,DECISION_FEE)
    from operators import MAX_VERTICES

ENTRY_FEE=4
SHAPE_FEE=96


@dataclass(frozen=True)
class ShapeGate:
    n: int
    optimistic_grouped_lower: int
    pessimistic_fixed_pair_upper: int
    provable_reference: bool
    fee: int


@dataclass(frozen=True)
class ViewSelectionResult:
    representation: RepresentationResult
    verification: Any
    shape_gate: ShapeGate|None
    total_budget: int

    @property
    def verification_work(self):
        return self.verification.work_units if self.verification is not None else 0
    @property
    def work(self):
        return self.verification_work+self.representation.work
    @property
    def ok(self):
        return self.verification is not None and self.verification.ok and self.representation.ok


def shape_gate_for(n:int)->ShapeGate:
    """Mathematical necessary dominance condition; no inventory or density."""
    if type(n) is not int or not 0<=n<=MAX_VERTICES:raise ValueError("n")
    w=max(1,(n+63)//64);g=int(n>0)
    # Minimal possible group counts, no functional records, no matched
    # joins, zero occupied edges. Omit further metadata/count work from
    # lower bound; include unavoidable existing decision + gate fees.
    lo=(ENTRY_FEE+SHAPE_FEE+DECISION_FEE+
        _group_assembly_charge(n,0,g,0,g,g,0,w)+
        _audit_interval(n,0,g,0,g,g,g,0,0,w)[0]+_build_charge(n,0,w,False))
    pairs=n*(n-1)//2
    hi=n+pairs+_build_charge(n,pairs,w,True)
    return ShapeGate(n,lo,hi,lo>=hi,SHAPE_FEE)


def _pair_edge(a,ra,b,rb):
    if a.subject==b.subject and a.predicate==b.predicate:
        if a.object==b.object:return "same_proposition"
        if ra.functional:return "functional_conflict"
    if a.source==b.source:
        if ((a.object==b.subject and ra.target==rb.domain) or
                (b.object==a.subject and rb.target==ra.domain)):
            return "coobserved_typed_join"
        if a.subject==b.subject:return "coobserved_subject"
    return "unknown"


def _from_verified_edges(world,view,owner,budget):
    """Private seam reached only by successful actual current-view verifier."""
    generation=view.generation;scope=view.context;sv=view.scope_version
    n=len(view.edges);m=_Meter(budget-ENTRY_FEE,n)
    gate=None;decision=None;pre=ENTRY_FEE;route_start=None
    route_work=build_work=audit_work=0;audit=None
    def finish(status,reason,graph=None,grouped=None,receipts=()):
        if status!="built":graph=grouped=None;receipts=()
        return RepresentationResult(owner,generation,scope,sv,status,reason,graph,
                    decision,grouped,receipts,audit,pre,route_work,build_work,audit_work,budget),gate
    try:
        _pin(world,owner,generation,scope,sv,m)
        m.pay(SHAPE_FEE);gate=shape_gate_for(n)
        m.pay(2+n*(3+_L(n)))
        edges=tuple(sorted(view.edges,key=lambda e:e.id))
        # Already verified complete view: cheap canonical edge inventory,
        # cache current role metadata; never reread world.records here.
        inventory=[];ids=[];role_cache={};last=None
        P={};FP={};F={};S={};SP={};SF={};SFP={};I={};O={}
        nf=selfjoins=0
        def add(table,tag):
            m.pay(2);table[tag]=table.get(tag,0)+1
        for edge in edges:
            m.pay(8)
            m.need(type(edge.id) is str and (last is None or edge.id>last) and
                   edge.context==scope and edge.version==generation and edge.scope_version==sv and
                   edge.status=="observation" and edge.polarity==1,"verified_edge_pin")
            last=edge.id;ids.append(edge.id)
            role=role_cache.get(edge.predicate)
            if role is None:
                m.pay(4)
                role=world.schema.get(edge.predicate)
                m.need(role is not None and type(role.functional) is bool,
                       "verified_role_stale")
                role_cache[edge.predicate]=role
            m.pay(2)
            m.need(role.functional==edge.functional,"verified_role_mismatch")
            if gate.provable_reference:
                m.pay(1);inventory.append((edge,role,None,None,None,None,None))
                continue
            # Actual typed tags from authenticated EdgeRef + schema.
            m.pay(9)
            p=(edge.subject,edge.predicate,edge.object)
            f=(edge.subject,edge.predicate) if role.functional else None
            s=(edge.source,edge.subject)
            incoming=(edge.source,edge.object,role.target)
            outgoing=(edge.source,edge.subject,role.domain)
            add(P,p);add(S,s);add(SP,(edge.source,)+p);add(I,incoming);add(O,outgoing)
            if f is not None:
                nf+=1;add(F,f);add(FP,p);add(SF,(edge.source,)+f);add(SFP,(edge.source,)+p)
            if incoming==outgoing:selfjoins+=1
            inventory.append((edge,role,p,f,s,incoming,outgoing))
        m.pay(1+n);ids=tuple(ids)
        if gate.provable_reference:
            route="pair";reason="shape_abstain_reference";pre=ENTRY_FEE+m.work
        else:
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
            m.pay(DECISION_FEE)
            pairs=n*(n-1)//2;w=m.words
            lo=max(0,PS,(J+1)//2-forbidden);hi=min(pairs-forbidden,PS+J)
            m.need(0<=lo<=hi<=pairs-forbidden,"count_bound_invariant")
            elo=forbidden+lo;ehi=forbidden+hi
            ga=_group_assembly_charge(n,nf,len(P),len(F),len(S),len(I),gj,w)
            alo,ahi=_audit_interval(n,nf,len(P),len(F),len(S),len(I),len(O),gj,matched,w)
            gl=ga+_build_charge(n,elo,w,False)+alo
            gu=ga+_build_charge(n,ehi,w,False)+ahi
            pl=pairs+(3+pairs+elo)+4+_build_charge(n,elo,w,True)
            pu=pairs+(3+pairs+ehi)+4+_build_charge(n,ehi,w,True)
            fixed_pair_lower=n+pairs+_build_charge(n,elo,w,True)
            pre=ENTRY_FEE+m.work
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
                prop_mask=PM[p];hard=FM[f]&~prop_mask if f is not None else 0
                rows.append((prop_mask|SM[s]|OM.get(incoming,0)|IM.get(outgoing,0))&~hard&~(1<<i))
                forbid.append(hard)
            m.pay(2+2*n);rr,ff=tuple(rows),tuple(forbid)
            pp=_sort_masks(PM.values(),m);fs=_sort_masks(FM.values(),m);ss=_sort_masks(SM.values(),m)
            joins=[]
            for key,mask in IM.items():
                m.pay(3);other=OM.get(key,0)
                if other:joins.append((mask,other))
            jj=_sort_masks(joins,m,width=2)
            m.pay(10);cert=GroupCertificate(owner,generation,scope,sv,ids,pp,fs,ss,jj,True)
            m.pay(4);route_work=m.work-route_start
            if route_work!=ga:raise AssertionError("group assembly schedule")
            build=build_selected_from_masks(ids,rr,ff,budget=m.budget-m.work)
            build_work=build.work
            if not build.ok:return finish(build.status,"constructor:"+build.reason)
            if world.version!=generation or world.scope_versions.get(scope)!=sv:
                raise _Refuse("changed_during_build")
            grouped=GroupedFactGraph("built","verified_view_group_masks",build.graph,cert,
                                      route_work,build,m.budget-route_start)
            audit=verify_group_certificate(world,grouped,owner=owner,budget=m.budget-m.work-build_work)
            audit_work=audit.work
            if not audit.ok:return finish(audit.status,"group_audit:"+audit.reason)
            actual=route_work+build_work+audit_work
            if not alo<=audit_work<=ahi or not gl<=actual<=gu or pre+actual>=fixed_pair_lower:
                raise AssertionError("group guarantee")
            return finish("built",reason,build.graph,grouped)
        e=[];f=[];receipts=[]
        for i,(a,ra,*_) in enumerate(inventory):
            for j in range(i+1,n):
                m.pay(1);b,rb,*_=inventory[j]
                rel=_pair_edge(a,ra,b,rb)
                receipts.append(InventoryPairReceipt(ids[i],ids[j],rel))
                if rel=="functional_conflict":f.append((ids[i],ids[j]))
                elif rel!="unknown":e.append((ids[i],ids[j]))
        m.pay(3+len(receipts)+len(e)+len(f));e,f,rec=tuple(e),tuple(f),tuple(receipts)
        m.pay(4);route_work=m.work-route_start
        occupied=len(e)+len(f)
        if decision is not None and (not elo<=occupied<=ehi or len(f)!=forbidden):
            raise AssertionError("pair bound")
        build=build_selected_from_explicit_pairs(ids,e,f,budget=m.budget-m.work)
        build_work=build.work
        if not build.ok:return finish(build.status,"constructor:"+build.reason)
        if world.version!=generation or world.scope_versions.get(scope)!=sv:
            raise _Refuse("changed_during_build")
        if decision is not None and not pl<=route_work+build_work<=pu:
            raise AssertionError("pair charge interval")
        return finish("built",reason,build.graph,None,rec)
    except _Budget:
        if route_start is None:pre=ENTRY_FEE+m.work
        else:route_work=m.work-route_start
        return finish("budget_exhausted","view_preflight_or_route_budget")
    except _Refuse as exc:
        if route_start is None:pre=ENTRY_FEE+m.work
        else:route_work=m.work-route_start
        return finish("refused",str(exc))


def select_verified_view_representation(world,view,verification_budget,*,owner:str,total_budget:int)->ViewSelectionResult:
    """Public call verifies current view itself; no externally injected receipt."""
    from .extraction import verify_current_view
    return _verified_view_select(world,view,verification_budget,owner,total_budget,verify_current_view)


def _verified_view_select(world,view,verification_budget,owner,total_budget,verify_current_view_fn):
    """Private pinned-package test seam; public never accepts replacement."""
    if type(total_budget) is not int or total_budget<0:raise ValueError("total budget")
    def failed(status,reason,verification=None,entry=0):
        # No authority from failed view verification.
        rep=RepresentationResult(owner,getattr(view,"generation",""),getattr(view,"context",""),
               getattr(view,"scope_version",""),status,reason,None,None,None,(),None,entry,0,0,0,
               max(0,total_budget-(verification.work_units if verification is not None else 0)))
        return ViewSelectionResult(rep,verification,None,total_budget)
    if total_budget<ENTRY_FEE:return failed("budget_exhausted","entry_budget")
    # Common verification exactly once; its own existing logical ledger
    # capped by overall remaining work, not duplicated in representation.
    vb=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,total_budget-ENTRY_FEE))
    verified=verify_current_view_fn(world,view,vb,owner=owner)
    if not verified.ok or not view.complete:return failed("refused","current_view:"+verified.reason,verified,ENTRY_FEE)
    if len(view.edges)>MAX_VERTICES:return failed("refused","view_vertex_cap",verified,ENTRY_FEE)
    remainder=total_budget-verified.work_units
    if remainder<ENTRY_FEE:return failed("budget_exhausted","view_budget",verified,0)
    r,gate=_from_verified_edges(world,view,owner,remainder)
    return ViewSelectionResult(r,verified,gate,total_budget)
