"""Exact query-local HKB compatibility masks without pair receipt inventory.

Production grouping uses bounded dictionaries of bit masks. Independent
audit uses sorted tag partitions and row reconstruction from certificate
groups, plus separate current-record validation. This is structural
compatibility only, not a second store, novel facts, or native execution.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_left
from typing import Any

try:
    from .operators import CompatibilityGraph,MAX_VERTICES
    from .constructor_selector import build_selected_from_masks,SelectedBuildReceipt
except ImportError:
    from operators import CompatibilityGraph,MAX_VERTICES
    from constructor_selector import build_selected_from_masks,SelectedBuildReceipt


@dataclass(frozen=True)
class GroupCertificate:
    owner: str
    generation: str
    scope: str
    scope_version: str
    ids: tuple[str,...]
    propositions: tuple[int,...]
    functional_slots: tuple[int,...]
    source_subjects: tuple[int,...]
    # (incoming, outgoing) for one matching source,node,type key
    typed_joins: tuple[tuple[int,int],...]
    closed_view_checked: bool=False


@dataclass(frozen=True)
class GroupedFactGraph:
    status: str
    reason: str
    graph: CompatibilityGraph|None
    certificate: GroupCertificate|None
    group_work: int
    build_receipt: SelectedBuildReceipt|None
    budget: int

    @property
    def work(self):
        return self.group_work+(self.build_receipt.work if self.build_receipt is not None else 0)

    @property
    def ok(self):
        return self.status=="built" and self.graph is not None and self.certificate is not None


@dataclass(frozen=True)
class GroupAuditReceipt:
    status: str
    reason: str
    work: int
    budget: int

    @property
    def ok(self):return self.status=="verified"


@dataclass(frozen=True)
class PairExplanation:
    owner: str
    generation: str
    scope: str
    scope_version: str
    left: str
    right: str
    status: str
    relation: str|None
    reason: str
    work: int
    budget: int


class _Budget(Exception):pass
class _Refuse(Exception):pass


class _Meter:
    def __init__(self,budget,n):
        if type(budget) is not int or budget<0:raise ValueError("nonnegative grouped budget")
        self.budget=budget;self.work=0
        self.words=max(1,(min(max(0,n),MAX_VERTICES)+63)//64)
    def pay(self,s=0,b=0):
        cost=s+self.words*b
        if self.work+cost>self.budget:raise _Budget
        self.work+=cost
    def need(self,condition,reason):
        if not condition:raise _Refuse(reason)


def _name(x):
    return type(x) is str and bool(x.strip())


def _pin(world,owner,generation,scope,scope_version,m):
    m.pay(8)
    m.need(all(_name(x) for x in (owner,generation,scope,scope_version)),"pin_shape")
    m.need(world.version==generation and world.scope_versions.get(scope)==scope_version,
           "stale_generation_or_scope")


def _sorted_ids(keys,m):
    m.pay(3)
    m.need(type(keys) is tuple and len(keys)<=MAX_VERTICES,"bounded_id_tuple")
    seen=set()
    for key in keys:
        m.pay(4)
        m.need(_name(key) and key not in seen,"duplicate_or_invalid_id")
        seen.add(key)
    m.pay(len(keys)*(2+max(1,len(keys).bit_length())))
    return tuple(sorted(keys))


def _read(world,key,scope,m):
    """Production bounded record and type lookup, no global enumeration."""
    m.pay(10)
    r=world.records.get(key)
    m.need(r is not None and r.key==key and r.scope==scope and r.origin=="observation",
           "missing_foreign_or_nonobservation")
    m.need(all(_name(x) for x in (r.subject,r.role,r.obj,r.source)),"fact_shape")
    m.pay(7)
    role=world.schema.get(r.role)
    m.need(role is not None and type(role.functional) is bool and
           _name(role.domain) and _name(role.target) and
           world.entities.get(r.subject)==role.domain and world.entities.get(r.obj)==role.target,
           "ill_typed_fact")
    return r,role


def _sort_masks(values,m,width=1):
    # The inventory is bounded by the query's number of IDs. Charge
    # comparisons/materialization with graph-width mask compare convention.
    n=len(values)
    m.pay(2+n+n*max(1,n.bit_length()),width*n*max(1,n.bit_length()))
    return tuple(sorted(values))


def _grouped(world,keys,owner,generation,scope,scope_version,budget,closed):
    n=len(keys) if type(keys) is tuple else 0
    m=_Meter(budget,n)
    build=None
    try:
        _pin(world,owner,generation,scope,scope_version,m)
        ids=_sorted_ids(keys,m)
        P={};F={};S={};I={};O={};meta=[]
        for i,key in enumerate(ids):
            r,role=_read(world,key,scope,m)
            m.pay(7,1)
            bit=1<<i
            p=(r.subject,r.role,r.obj)
            f=(r.subject,r.role) if role.functional else None
            s=(r.source,r.subject)
            incoming=(r.source,r.obj,role.target)
            outgoing=(r.source,r.subject,role.domain)
            # Five bounded dictionary mask updates; functional independent
            # from positive co-observation/source groups.
            for table,tag in ((P,p),(S,s),(I,incoming),(O,outgoing)):
                m.pay(2,1);table[tag]=table.get(tag,0)|bit
            if f is not None:
                m.pay(2,1);F[f]=F.get(f,0)|bit
            m.pay(1);meta.append((p,f,s,incoming,outgoing))
        rows=[];forbid=[]
        for i,(p,f,s,incoming,outgoing) in enumerate(meta):
            # Exact equivalence:
            # joins = O[source,obj,target] OR I[source,subject,domain].
            # Functional conflict overrides both joins and shared subject.
            m.pay(8,11)
            prop=P[p]
            conflict=(F[f]&~prop) if f is not None else 0
            positive=(prop|S[s]|O.get(incoming,0)|I.get(outgoing,0))&~conflict&~(1<<i)
            rows.append(positive);forbid.append(conflict)
        m.pay(2+2*n)
        rr,ff=tuple(rows),tuple(forbid)
        pp=_sort_masks(P.values(),m);fs=_sort_masks(F.values(),m);ss=_sort_masks(S.values(),m)
        joins=[]
        for tag,in_mask in I.items():
            m.pay(3)
            out_mask=O.get(tag,0)
            if out_mask:joins.append((in_mask,out_mask))
        jj=_sort_masks(joins,m,width=2)
        m.pay(10)
        cert=GroupCertificate(owner,generation,scope,scope_version,ids,pp,fs,ss,jj,closed)
        # Precharge final current-pin evaluation so a cutoff cannot expose
        # a graph built without end-of-operation generation/scope check.
        m.pay(4)
        build=build_selected_from_masks(ids,rr,ff,budget=budget-m.work)
        if not build.ok:
            return GroupedFactGraph(build.status,"constructor:"+build.reason,None,None,m.work,build,budget)
        if world.version!=generation or world.scope_versions.get(scope)!=scope_version:
            raise _Refuse("changed_during_build")
        return GroupedFactGraph("built","exact_group_masks",build.graph,cert,m.work,build,budget)
    except _Budget:
        return GroupedFactGraph("budget_exhausted","group_budget",None,None,m.work,build,budget)
    except _Refuse as exc:
        return GroupedFactGraph("refused",str(exc),None,None,m.work,build,budget)


def grouped_fact_graph(world:Any,*,keys:tuple[str,...],owner:str,generation:str,
                        scope:str,scope_version:str,budget:int)->GroupedFactGraph:
    """Exact pair classification on supplied current IDs only, not query closure."""
    return _grouped(world,keys,owner,generation,scope,scope_version,budget,False)


def qualified_grouped_fact_graph(world,view,extraction_budget,*,owner:str,budget:int):
    """Current complete view verification then grouped build; two ledgers.

    Returns (GroupedFactGraph, existing view Verification). Verification's
    work_units are separate. Public API does not accept a replacement
    verifier or caller assertion of closure.
    """
    from .extraction import verify_current_view
    return _qualified_view_build(world,view,extraction_budget,owner,budget,verify_current_view)


def _qualified_view_build(world,view,extraction_budget,owner,budget,verify_current_view_fn):
    # Private seam for independently obtained pinned-package tests.
    if type(budget) is not int or budget<0:raise ValueError("budget")
    verification=verify_current_view_fn(world,view,extraction_budget,owner=owner)
    if not verification.ok or not view.complete:
        return GroupedFactGraph("refused","current_view:"+verification.reason,
                                None,None,0,None,budget),verification
    # Verified bounded tuple: charge extraction of its current keys.
    charge=4+len(view.edges)*2
    if charge>budget:
        return GroupedFactGraph("budget_exhausted","view_key_budget",None,None,0,None,budget),verification
    keys=tuple(e.id for e in view.edges)
    r=_grouped(world,keys,owner,view.generation,view.context,view.scope_version,budget-charge,True)
    return replace(r,group_work=r.group_work+charge,budget=budget),verification


def _audit_tags(world,ids,scope,m):
    """Independent sorted-tag inventory, no production dictionary masks."""
    propositions=[];functional=[];subjects=[];incoming=[];outgoing=[]
    for i,key in enumerate(ids):
        m.pay(12)
        fact=world.records.get(key)
        m.need(fact is not None and fact.key==key and fact.scope==scope and fact.origin=="observation",
               "audit_current_fact")
        role=world.schema.get(fact.role)
        m.need(role is not None and type(role.functional) is bool and
          all(_name(x) for x in (fact.subject,fact.role,fact.obj,fact.source,role.domain,role.target))
          and world.entities.get(fact.subject)==role.domain and world.entities.get(fact.obj)==role.target,
          "audit_fact_type")
        m.pay(6)
        propositions.append(((fact.subject,fact.role,fact.obj),i))
        if role.functional:functional.append(((fact.subject,fact.role),i))
        subjects.append(((fact.source,fact.subject),i))
        incoming.append(((fact.source,fact.obj,role.target),i))
        outgoing.append(((fact.source,fact.subject,role.domain),i))
    def partition(tags):
        length=len(tags);m.pay(2+length*(2+max(1,length.bit_length())))
        tags.sort()
        groups=[];prev=None;mask=0
        for tag,i in tags:
            m.pay(3,2)
            if tag!=prev:
                if mask:groups.append((prev,mask))
                prev=tag;mask=0
            mask|=1<<i
        m.pay(2)
        if mask:groups.append((prev,mask))
        return groups
    p=partition(propositions);f=partition(functional);s=partition(subjects)
    ii=partition(incoming);oo=partition(outgoing)
    pairs=[];a=b=0
    while a<len(ii) and b<len(oo):
        m.pay(4)
        ki,mi=ii[a];ko,mo=oo[b]
        if ki==ko:
            pairs.append((mi,mo));a+=1;b+=1
        elif ki<ko:a+=1
        else:b+=1
    # Independent canonical mask order, exact certificate membership.
    def masks(groups):
        m.pay(1+len(groups))
        return _sort_masks([mask for _,mask in groups],m)
    return masks(p),masks(f),masks(s),_sort_masks(pairs,m,width=2)


def _bits(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask^=bit


def verify_group_certificate(world,result:GroupedFactGraph,*,owner:str,budget:int)->GroupAuditReceipt:
    """Independent current inventory/group proof and exact mask reconstruction.

    Verifies structural parity, not external query closure; that requires the
    separately authenticated current view. Uses a different sorted-partition
    construction and scatter reconstruction, not production row lookups.
    """
    n=result.graph.size if isinstance(result,GroupedFactGraph) and isinstance(result.graph,CompatibilityGraph) else 0
    m=_Meter(budget,n)
    try:
        m.pay(8)
        m.need(type(result) is GroupedFactGraph and result.ok and
               type(result.certificate) is GroupCertificate and isinstance(result.graph,CompatibilityGraph),
               "audit_result_shape")
        cert=result.certificate;graph=result.graph
        m.need(owner==cert.owner and type(cert.closed_view_checked) is bool,"audit_owner")
        _pin(world,owner,cert.generation,cert.scope,cert.scope_version,m)
        ids=_sorted_ids(cert.ids,m)
        m.pay(3+n)
        m.need(ids==cert.ids==graph.ids,"audit_id_inventory")
        # Expected current grouping from independent tag-sort partitions.
        expected=_audit_tags(world,ids,cert.scope,m)
        actual=(cert.propositions,cert.functional_slots,cert.source_subjects,cert.typed_joins)
        for groups,exp in zip(actual,expected):
            m.pay(3)
            m.need(type(groups) is tuple and len(groups)==len(exp),"audit_group_count")
            # Bound comparison and reject oversized masks before equality.
            for item,expected_item in zip(groups,exp):
                m.pay(3,2)
                if type(expected_item) is tuple:
                    m.need(type(item) is tuple and len(item)==2 and
                           all(type(x) is int and 0<x and x.bit_length()<=n for x in item),
                           "audit_join_shape")
                else:
                    m.need(type(item) is int and 0<item and item.bit_length()<=n,"audit_group_mask")
                m.need(item==expected_item,"audit_group_membership")
        # Independent scatter reconstruction, no per-record tag lookup.
        m.pay(4+4*n)
        p=[0]*n;f=[0]*n;s=[0]*n;j=[0]*n
        for groups,dest in ((cert.propositions,p),(cert.functional_slots,f),(cert.source_subjects,s)):
            for mask in groups:
                m.pay(1)
                for v in _bits(mask):
                    m.pay(2,3);dest[v]=mask
        for incoming,outgoing in cert.typed_joins:
            m.pay(2)
            for v in _bits(incoming):
                m.pay(2,4);j[v]|=outgoing
            for v in _bits(outgoing):
                m.pay(2,4);j[v]|=incoming
        for i in range(n):
            m.pay(4,9)
            conflict=f[i]&~p[i]
            positive=(p[i]|s[i]|j[i])&~conflict&~(1<<i)
            m.need(graph.rows[i]==positive and graph.forbidden[i]==conflict,"audit_graph_mask")
        _pin(world,owner,cert.generation,cert.scope,cert.scope_version,m)
        return GroupAuditReceipt("verified","group_mask_parity",m.work,budget)
    except _Budget:
        return GroupAuditReceipt("budget_exhausted","group_audit_budget",m.work,budget)
    except _Refuse as exc:
        return GroupAuditReceipt("refused",str(exc),m.work,budget)


def explain_grouped_pair(world,result:GroupedFactGraph,left:str,right:str,*,owner:str,budget:int)->PairExplanation:
    """Two-current-record explanation, not a stored pair receipt or truth."""
    n=result.graph.size if isinstance(result,GroupedFactGraph) and isinstance(result.graph,CompatibilityGraph) else 0
    m=_Meter(budget,n)
    cert=result.certificate if isinstance(result,GroupedFactGraph) else None
    generation=cert.generation if isinstance(cert,GroupCertificate) else ""
    scope=cert.scope if isinstance(cert,GroupCertificate) else ""
    sv=cert.scope_version if isinstance(cert,GroupCertificate) else ""
    try:
        m.pay(6)
        m.need(type(result) is GroupedFactGraph and result.ok and type(cert) is GroupCertificate and
               owner==cert.owner and _name(left) and _name(right) and left!=right,
               "explanation_shape_or_owner")
        _pin(world,owner,generation,scope,sv,m)
        # Certificate IDs ordered by the builder. Check graph identity
        # inventory before lookup; charge bounded tuple compare/search.
        m.pay(n+4+2*max(1,n.bit_length()))
        ids=cert.ids
        m.need(type(ids) is tuple and ids==result.graph.ids,"explanation_id_inventory")
        i=bisect_left(ids,left);j=bisect_left(ids,right)
        m.need(i<n and j<n and ids[i]==left and ids[j]==right,"pair_outside_inventory")
        a,ra=_read(world,left,scope,m);b,rb=_read(world,right,scope,m)
        m.pay(12)
        if a.subject==b.subject and a.role==b.role:
            if a.obj==b.obj:rel="same_proposition"
            elif ra.functional:rel="functional_conflict"
            else:rel=None
        else:rel=None
        if rel is None:
            if a.source==b.source and ((a.obj==b.subject and ra.target==rb.domain)
                       or (b.obj==a.subject and rb.target==ra.domain)):
                rel="coobserved_typed_join"
            elif a.source==b.source and a.subject==b.subject:rel="coobserved_subject"
            else:rel="unknown"
        m.pay(3,3)
        bit=1<<j
        positive=bool(result.graph.rows[i]&bit);hard=bool(result.graph.forbidden[i]&bit)
        m.need(hard==(rel=="functional_conflict") and positive==(rel not in ("unknown","functional_conflict")),
               "pair_mask_mismatch")
        _pin(world,owner,generation,scope,sv,m)
        return PairExplanation(owner,generation,scope,sv,left,right,"explained",rel,"current_pair",m.work,budget)
    except _Budget:
        status="budget_exhausted";reason="explanation_budget"
    except _Refuse as exc:
        status="refused";reason=str(exc)
    return PairExplanation(owner,generation,scope,sv,left,right,status,None,reason,m.work,budget)
