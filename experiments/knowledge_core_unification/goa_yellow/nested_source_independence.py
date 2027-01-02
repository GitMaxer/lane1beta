"""Bounded conditional source-independence over a verified nested Law DAG.

No filtering of HKB itself: the strict unfiltered caller-catalog read must
first be current, complete, conflict-free, independently verified and replayed.
Only its closed observed slots are available to this query-local diagnostic.
Because a filtered derivation is a subset of unfiltered reachable branches, any
missing/truncated slot encountered by the support search is a refusal, never
negative evidence. Actual functional conflicts cannot be masked away.

For a candidate observed head group s, every selected observed body/guard
group must avoid s, caller exclusions and the UNION of all selected Law.sources
(including sibling subproof fit groups). The candidate head group must also
avoid every selected law's fit groups. Reusing the same source group is not
additional independence; optional pairwise leaf disjointness is a stricter
diagnostic than upstream HKB's simple law-support semantics. Neither mode
asserts HKB support, verified facts, source authenticity, native or write rights.
"""
from collections import defaultdict
from dataclasses import dataclass,replace

from .law_catalog import CatalogBudget,MAX_WORK
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget,EdgeRef
from .qualified_catalog_read import read_qualified_catalog


@dataclass(frozen=True)
class IndependenceBudget:
    max_groups:int=256
    max_states_per_bucket:int=256
    max_states:int=16384
    max_relation_states:int=4096
    max_nodes:int=8192
    max_head_groups:int=256
    max_witness_nodes:int=8192
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative independence caps required")
        if (self.max_groups>1024 or self.max_states_per_bucket>4096 or self.max_states>65536
                or self.max_relation_states>8192 or self.max_nodes>65536
                or self.max_head_groups>1024 or self.max_witness_nodes>65536):
            raise ValueError("independence hard cap")


@dataclass(frozen=True)
class SourceProofNode:
    id:int
    kind:str
    subject:str
    predicate:str
    object:str
    observed_edge_id:str|None=None
    law_key:str|None=None
    children:tuple[int,...]=()
    guard_edge_id:str|None=None


@dataclass(frozen=True)
class SourceCandidate:
    object:str
    head_group:str
    head_edge_id:str
    status:str # independent_conditional | no_independent_derivation | excluded_head_group
    root_node:int|None=None
    leaf_groups:tuple[str,...]=()
    selected_fit_groups:tuple[str,...]=()


@dataclass(frozen=True)
class NestedSourceIndependence:
    status:str
    reason:str
    base:object
    candidates:tuple[SourceCandidate,...]
    unobserved_conditional_values:tuple[str,...]
    nodes:tuple[SourceProofNode,...]
    caller_exclusions:tuple[str,...]
    pairwise_distinct_leaves:bool
    mode:str
    base_work:int
    support_work:int
    witness_work:int
    support_complete:bool
    relation_states:int
    antichain_states:int
    dominated_states:int
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

    @property
    def work_units(self):return self.base_work+self.support_work+self.witness_work


@dataclass(frozen=True)
class SourceWitnessVerification:
    ok:bool
    reason:str
    work_units:int
    witnesses_checked:int=0


class _Limit(Exception):pass
class _Invalid(Exception):pass


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit("source_work_limit")
        self.work+=n
    def sort(self,values,key=None):
        n=len(values);self.charge(n*(1+n.bit_length()))
        return tuple(sorted(values,key=key))


@dataclass(frozen=True)
class _State:
    leaf:int
    fit:int
    payload:object


def _text(x):return type(x) is str and 0<len(x)<=1024 and bool(x.strip())


class _Index:
    def __init__(self,view,laws,exclusions,b,m):
        self.view=view;self.b=b;self.m=m
        self.slots={};self.edges={};self.by_head={};self.laws={}
        groups=set()
        for e in view.edges:
            m.charge()
            if type(e) is not EdgeRef or e.id in self.edges:
                raise _Invalid("invalid_current_edge")
            self.edges[e.id]=e;groups.add(e.source)
            if len(groups)>b.max_groups:raise _Limit("source_group_limit")
        for s in view.slots:
            m.charge();key=s.subject,s.predicate
            if key in self.slots or s.status not in ("observed","missing"):
                raise _Invalid("nonclosed_or_conflicting_unfiltered_slot")
            self.slots[key]=s
        for law in laws:
            m.charge()
            if law.key in self.laws:raise _Invalid("duplicate_law")
            self.laws[law.key]=law;self.by_head.setdefault(law.head,[]).append(law)
            for g in law.sources:
                m.charge();groups.add(g)
                if len(groups)>b.max_groups:raise _Limit("source_group_limit")
        for g in exclusions:
            m.charge();groups.add(g)
            if len(groups)>b.max_groups:raise _Limit("source_group_limit")
        self.groups=m.sort(groups)
        self.words=max(1,(len(self.groups)+63)//64)
        m.charge(len(self.groups)*self.words)
        self.bits={g:1<<i for i,g in enumerate(self.groups)}
        self.fit_masks={}
        for law in laws:
            mask=0
            for g in law.sources:
                m.charge(self.words);mask|=self.bits[g]
            self.fit_masks[law.key]=mask
        self.excluded=0
        for g in exclusions:
            m.charge(self.words);self.excluded|=self.bits[g]

    def rows(self,subject,predicate):
        self.m.charge()
        slot=self.slots.get((subject,predicate))
        if slot is None:raise _Invalid("unfiltered_slot_not_closed")
        if slot.status not in ("observed","missing"):
            raise _Invalid("unfiltered_actual_conflict")
        return slot.edge_ids

    def decode(self,mask):
        out=[]
        for i,g in enumerate(self.groups):
            self.m.charge(self.words)
            if mask & (1<<i):out.append(g)
        return tuple(out)


class _Arena:
    def __init__(self,b,m):
        self.b=b;self.m=m;self.nodes=[];self.keys={}
    def add(self,kind,subject,predicate,obj,edge=None,law=None,children=(),guard=None):
        key=kind,subject,predicate,obj,edge,law,children,guard
        self.m.charge(1+len(children))
        if key in self.keys:return self.keys[key]
        if len(self.nodes)>=self.b.max_nodes:raise _Limit("source_proof_node_limit")
        i=len(self.nodes)
        self.nodes.append(SourceProofNode(i,kind,subject,predicate,obj,edge,law,children,guard))
        self.keys[key]=i
        return i


class _Search:
    def __init__(self,index,arena,blocked,pairwise):
        self.i=index;self.a=arena;self.b=index.b;self.m=index.m
        self.blocked=blocked;self.pairwise=pairwise
        self.memo={};self.active=set()
        self.relations=self.states=self.dominated=0
    def compatible(self,a,b):
        # Distinct candidate source, selected-fit union and optional pairwise
        # body group uniqueness, including recursively across sibling proofs.
        w=self.i.words
        self.m.charge(3*w)
        leaf=a.leaf|b.leaf;fit=a.fit|b.fit
        if leaf&fit:return None
        if self.pairwise:
            self.m.charge(w)
            if a.leaf&b.leaf:return None
        return leaf,fit
    def insert(self,bucket,leaf,fit,materialize):
        # Inclusion dominance is exact under monotone disjointness constraints:
        # smaller used leaf and fit masks are compatible with every partner or
        # head exclusion compatible with the dominated superset.
        visits=[];w=self.i.words
        for k,old in enumerate(bucket):
            self.m.charge(2*w)
            if old.leaf&leaf==old.leaf and old.fit&fit==old.fit:
                self.dominated+=1;return
            self.m.charge(2*w)
            if leaf&old.leaf==leaf and fit&old.fit==fit:visits.append(k)
        if len(bucket)-len(visits)>=self.b.max_states_per_bucket:
            raise _Limit("source_antichain_bucket_limit")
        if self.states>=self.b.max_states:raise _Limit("source_state_limit")
        self.m.charge(1+len(bucket))
        drop=set(visits)
        if drop:
            bucket[:]=[s for k,s in enumerate(bucket) if k not in drop]
            self.dominated+=len(drop)
        bucket.append(_State(leaf,fit,materialize()))
        self.states+=1
    def resolve(self,subject,predicate):
        self.m.charge()
        key=subject,predicate
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("recursive_source_dependency")
        if self.relations>=self.b.max_relation_states:raise _Limit("source_relation_state_limit")
        self.relations+=1;self.active.add(key)
        out={}
        for eid in self.i.rows(subject,predicate):
            self.m.charge();e=self.i.edges[eid];bit=self.i.bits[e.source]
            self.m.charge(self.i.words)
            if bit&self.blocked:continue
            self.insert(out.setdefault((e.object,"observed"),[]),bit,0,
                        lambda e=e:self.a.add("observed",subject,predicate,e.object,edge=e.id))
        for law in self.i.by_head.get(predicate,()):
            self.m.charge();fit=self.i.fit_masks[law.key]
            self.m.charge(self.i.words)
            if fit&self.blocked:continue
            start=[]
            if law.guard is None:
                self.insert(start,0,fit,lambda:((),None))
            else:
                gp,gv=law.guard
                for eid in self.i.rows(subject,gp):
                    self.m.charge();e=self.i.edges[eid];bit=self.i.bits[e.source]
                    self.m.charge(2*self.i.words)
                    if e.object!=gv or bit&(fit|self.blocked):continue
                    self.insert(start,bit,fit,lambda e=e:((),e.id))
            frontier={subject:start} if start else {}
            for p in law.path:
                nxt={}
                for entity,prior in frontier.items():
                    child=self.resolve(entity,p)
                    for (obj,_),states in child.items():
                        for s in prior:
                            for t in states:
                                self.m.charge()
                                masks=self.compatible(s,t)
                                if masks is None:continue
                                leaf,lf=masks
                                children,guard=s.payload
                                self.insert(nxt.setdefault(obj,[]),leaf,lf,
                                            lambda children=children,t=t,guard=guard:((*children,t.payload),guard))
                frontier=nxt
                if not frontier:break
            for obj,states in frontier.items():
                for s in states:
                    self.m.charge();children,guard=s.payload
                    self.insert(out.setdefault((obj,"conditional"),[]),s.leaf,s.fit,
                         lambda obj=obj,children=children,guard=guard:self.a.add("conditional",subject,predicate,obj,
                                                             law=law.key,children=children,guard=guard))
        self.active.remove(key);self.memo[key]=out
        return out


def _head_candidates(index,base):
    # All actual current groups at the observed head, deduplicated by actual
    # value/group, never by row count. The base output may prefer observed
    # nodes; independent source search still considers every conditional path.
    q=base.query;found={}
    for eid in index.rows(q.subject,q.predicate):
        index.m.charge();e=index.edges[eid]
        found.setdefault((e.object,e.source),e.id)
        if len(found)>index.b.max_head_groups:raise _Limit("head_group_limit")
    return index.m.sort(tuple(found.items()),key=lambda x:x[0])


def _support(index,base,mode,pairwise):
    m=index.m;a=_Arena(index.b,m)
    candidates=_head_candidates(index,base)
    seen_values={x[0][0] for x in candidates}
    m.charge(len(base.values))
    unobserved=tuple(v.object for v in base.values if v.object not in seen_values)
    # Skip expensive source proof search for no observed head groups.
    shared=None;out=[];stats=[0,0,0]
    def perform(blocked):
        s=_Search(index,a,blocked,pairwise)
        resolved=s.resolve(base.query.subject,base.query.predicate)
        stats[0]+=s.relations;stats[1]+=s.states;stats[2]+=s.dominated
        return resolved
    # Strong scalar control: evaluate each head source once even if it
    # supports multiple observed objects, then discard its search memo.
    grouped={}
    for (obj,g),eid in candidates:
        m.charge();grouped.setdefault(g,[]).append((obj,eid))
    for g,heads in grouped.items():
        m.charge();bit=index.bits[g]
        m.charge(index.words)
        if bit&index.excluded:
            for obj,eid in heads:
                m.charge();out.append(SourceCandidate(obj,g,eid,"excluded_head_group"))
            continue
        if mode=="shared_masks":
            if shared is None:shared=perform(index.excluded)
            paths=shared
        else:
            m.charge(index.words);paths=perform(index.excluded|bit)
        for obj,eid in heads:
            witness=None
            for s in paths.get((obj,"conditional"),()):
                m.charge(2*index.words)
                if not (s.leaf|s.fit)&bit:
                    witness=s;break
            if witness is None:
                out.append(SourceCandidate(obj,g,eid,"no_independent_derivation"))
            else:
                out.append(SourceCandidate(obj,g,eid,"independent_conditional",witness.payload,
                                           index.decode(witness.leaf),index.decode(witness.fit)))
    out=m.sort(out,key=lambda c:(c.object,c.head_group))
    # Return only witness-reachable proof nodes; no fabricated evidence.
    pending=[v.root_node for v in out if v.root_node is not None];used=set()
    while pending:
        k=pending.pop();m.charge()
        if k in used:continue
        if len(used)>=index.b.max_witness_nodes:raise _Limit("witness_output_limit")
        n=a.nodes[k];used.add(k);m.charge(len(n.children));pending.extend(n.children)
    keys=m.sort(used)
    nodes=tuple(a.nodes[k] for k in keys)
    return tuple(out),unobserved,nodes,stats


def _verify_witnesses(view,laws,base,candidates,nodes,exclusions,pairwise,b,m):
    """Independent grounded proof DAG replay over exact unfiltered slots.

    Checks positives and full candidate head-group inventory. Absence of a
    compatible support derivation is established by bounded search, not by
    this positive witness verifier alone.
    """
    if (type(candidates) is not tuple or type(nodes) is not tuple or
        len(candidates)>b.max_head_groups or len(nodes)>b.max_witness_nodes or
        type(exclusions) is not tuple or len(exclusions)>b.max_groups or
        type(laws) is not tuple or len(laws)>32 or len(view.edges)>4096 or len(view.slots)>4097):
        raise _Limit("witness_shape")
    m.charge(len(exclusions))
    if not all(_text(g) for g in exclusions) or len(set(exclusions))!=len(exclusions):
        raise _Invalid("invalid_caller_exclusions")
    es={};slots={};members={};declared={}
    for e in view.edges:
        m.charge()
        if type(e) is not EdgeRef or e.id in es:raise _Invalid("duplicate_or_malformed_current_edge")
        es[e.id]=e
    for s in view.slots:
        m.charge();key=s.subject,s.predicate
        if key in slots or type(s.edge_ids) is not tuple or len(s.edge_ids)>4096:
            raise _Invalid("duplicate_or_malformed_current_slot")
        slots[key]=s
        if s.status not in ("observed","missing"):raise _Invalid("nonclosed_or_conflicting_slot")
        m.charge(len(s.edge_ids));members[s.subject,s.predicate]=frozenset(s.edge_ids)
    for l in laws:
        m.charge()
        if l.key in declared or type(l.sources) is not tuple or len(l.sources)>256:
            raise _Invalid("duplicate_or_malformed_law")
        declared[l.key]=l
    q=base.query
    if len(candidates)>b.max_head_groups or len(nodes)>b.max_witness_nodes:raise _Limit("witness_shape")
    def observed(eid,subject,predicate,obj):
        m.charge()
        e=es.get(eid);slot=slots.get((subject,predicate))
        if e is None or slot is None or slot.status!="observed" or e.subject!=subject or e.predicate!=predicate or e.object!=obj:
            raise _Invalid("witness_edge_or_slot_mismatch")
        # Slot membership is independently proved by complete current base
        # verifier. Still verify membership in exact claimed slot here.
        m.charge()
        if eid not in members[subject,predicate]:raise _Invalid("witness_edge_not_in_slot")
        return e.source
    seen={};groups={};previous=-1
    for n in nodes:
        m.charge()
        if (type(n) is not SourceProofNode or type(n.id) is not int or n.id<=previous
                or type(n.children) is not tuple or len(n.children)>4
                or not all(_text(x) for x in (n.subject,n.predicate,n.object))):
            raise _Invalid("noncanonical_witness_nodes")
        previous=n.id
        if n.kind=="observed":
            if n.law_key is not None or n.children or n.guard_edge_id is not None or n.observed_edge_id is None:
                raise _Invalid("malformed_observed_witness")
            leaves={observed(n.observed_edge_id,n.subject,n.predicate,n.object)};fit=set()
        elif n.kind=="conditional":
            l=declared.get(n.law_key)
            if l is None or n.observed_edge_id is not None or l.head!=n.predicate or len(n.children)!=len(l.path):
                raise _Invalid("invalid_witness_law")
            m.charge(len(l.sources));fit=set(l.sources);leaves=set()
            subject=n.subject
            if l.guard:
                if n.guard_edge_id is None:raise _Invalid("missing_witness_guard")
                leaves.add(observed(n.guard_edge_id,subject,l.guard[0],l.guard[1]))
            elif n.guard_edge_id is not None:raise _Invalid("unexpected_witness_guard")
            for pred,k in zip(l.path,n.children):
                m.charge();child=seen.get(k)
                if child is None or child.subject!=subject or child.predicate!=pred:
                    raise _Invalid("invalid_directed_witness_child")
                a,z=groups[k];m.charge(len(a)+len(z))
                if pairwise and leaves&a:raise _Invalid("repeated_leaf_group")
                leaves.update(a);fit.update(z);subject=child.object
            if subject!=n.object:raise _Invalid("witness_endpoint_mismatch")
        else:raise _Invalid("unknown_witness_kind")
        if len(leaves|fit)>b.max_groups:raise _Limit("witness_group_limit")
        m.charge(len(leaves)+len(fit))
        if leaves&fit or leaves.intersection(exclusions) or fit.intersection(exclusions):
            raise _Invalid("witness_source_overlap")
        seen[n.id]=n;groups[n.id]=(leaves,fit)
    head=slots.get((q.subject,q.predicate))
    if head is None:raise _Invalid("missing_current_head_slot")
    expected={}
    for eid in head.edge_ids:
        m.charge();e=es[eid];expected.setdefault((e.object,e.source),eid)
    if len(expected)!=len(candidates):raise _Invalid("incomplete_head_source_inventory")
    checked=0;used=set()
    for c in candidates:
        m.charge()
        if (type(c) is not SourceCandidate or not all(_text(x) for x in (c.object,c.head_group,c.head_edge_id,c.status))
                or type(c.leaf_groups) is not tuple or type(c.selected_fit_groups) is not tuple
                or len(c.leaf_groups)>b.max_groups or len(c.selected_fit_groups)>b.max_groups):
            raise _Invalid("malformed_source_candidate")
        m.charge(len(c.leaf_groups)+len(c.selected_fit_groups))
        if not all(_text(g) for g in (*c.leaf_groups,*c.selected_fit_groups)):
            raise _Invalid("malformed_source_group_receipt")
        key=c.object,c.head_group
        if expected.pop(key,None)!=c.head_edge_id:raise _Invalid("head_source_receipt_mismatch")
        if c.status=="excluded_head_group":
            if c.head_group not in exclusions or c.root_node is not None or c.leaf_groups or c.selected_fit_groups:
                raise _Invalid("invalid_excluded_head_diagnostic")
            continue
        if c.head_group in exclusions:raise _Invalid("excluded_head_used")
        if c.status=="no_independent_derivation":
            if c.root_node is not None or c.leaf_groups or c.selected_fit_groups:raise _Invalid("invalid_negative_diagnostic")
            continue
        if c.status!="independent_conditional":raise _Invalid("unknown_source_status")
        n=seen.get(c.root_node)
        if n is None or n.kind!="conditional" or (n.subject,n.predicate,n.object)!=(q.subject,q.predicate,c.object):
            raise _Invalid("invalid_conditional_root")
        a,z=groups[n.id];m.charge(len(a)+len(z))
        if c.head_group in a or c.head_group in z or c.leaf_groups!=m.sort(a) or c.selected_fit_groups!=m.sort(z):
            raise _Invalid("head_source_or_fit_overlap")
        if len(c.leaf_groups)!=len(a) or len(c.selected_fit_groups)!=len(z):
            raise _Invalid("duplicated_source_group_receipt")
        pending=[n.id]
        while pending:
            k=pending.pop();m.charge()
            if k in used:continue
            used.add(k);child=seen[k];m.charge(len(child.children));pending.extend(child.children)
        checked+=1
    if expected or len(used)!=len(nodes):raise _Invalid("missing_head_or_unreferenced_witness")
    return checked


def verify_source_witnesses(view,laws,base,candidates,nodes,exclusions=(),pairwise=False,
                            budget=IndependenceBudget(),max_work_units=10000):
    m=_Meter(max_work_units)
    try:
        n=_verify_witnesses(view,laws,base,candidates,nodes,exclusions,pairwise,budget,m)
        return SourceWitnessVerification(True,"current_base_conditional_source_witnesses",m.work,n)
    except _Limit as e:return SourceWitnessVerification(False,str(e),m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return SourceWitnessVerification(False,str(e),m.work)


def qualify_nested_sources(world,query,*,binding,catalog,pin,laws,total_work_units,
                           catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
                           verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,
                               max_roles=128,max_role_checks=4096,max_lookups=4096,
                               max_rows=4096,max_edges=4096,max_nodes=2048),
                           independence_budget=IndependenceBudget(),caller_exclusions=(),
                           pairwise_distinct_leaves=False,mode="shared_masks",shared_prefix=True):
    """Strict caller-catalog base + bounded exact source compatibility + replay."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if mode not in ("shared_masks","scalar","fixed_fit_masks","fixed_scalar") or type(pairwise_distinct_leaves) is not bool:
        raise ValueError("explicit source compatibility mode required")
    if (type(caller_exclusions) is not tuple or len(caller_exclusions)>independence_budget.max_groups
            or not all(_text(g) for g in caller_exclusions) or len(set(caller_exclusions))!=len(caller_exclusions)):
        raise ValueError("bounded distinct caller exclusions required")
    base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,shared_prefix=shared_prefix)
    bw=base.work_units;m=_Meter(total_work_units-bw);vw=0;stats=[0,0,0]
    def finish(status,reason,cs=(),uv=(),nodes=(),complete=False):
        return NestedSourceIndependence(status,reason,base,cs,uv,nodes,caller_exclusions,
                  pairwise_distinct_leaves,mode,bw,m.work,vw,complete,*stats)
    if base.status not in ("fact","conditional_derived") or not base.replay_verified:
        return finish("unqualified","unfiltered_base:"+base.reason)
    try:
        selected=base.read.selection
        # Re-materialize the exact selected current Laws for the diagnostic.
        m.charge(2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                       for d in selected.declarations)+len(selected.dependency_roles))
        admitted=selected.materialize(binding)
        local=base.read.nested
        if local.conflicts or not local.complete:raise _Invalid("unfiltered_conflict_or_incomplete")
        idx=_Index(local.view,admitted,caller_exclusions,independence_budget,m)
        if mode in ("fixed_fit_masks","fixed_scalar"):
            from .nested_source_fixed import fixed_support
            cs,uv,nodes,stats=fixed_support(idx,local,mode,pairwise_distinct_leaves)
        else:
            cs,uv,nodes,stats=_support(idx,local,mode,pairwise_distinct_leaves)
        check=verify_source_witnesses(local.view,admitted,local,cs,nodes,caller_exclusions,
                  pairwise_distinct_leaves,independence_budget,total_work_units-bw-m.work)
        vw=check.work_units
        if not check.ok:return finish("deferred","witness:"+check.reason)
        return finish("diagnostic_complete","exact_conditional_source_compatibility",cs,uv,nodes,True)
    except _Limit as e:return finish("deferred",str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish("refused",str(e))


def verify_source_diagnostic_current(world,query,result,*,binding,catalog,pin,laws,
        total_work_units,caller_exclusions=(),pairwise_distinct_leaves=False,
        scalar_mode="scalar",catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
            max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget()):
    """Optional costly external full diagnostic verification, including negatives.

    Recompute the exact current strict unfiltered caller-catalog read and
    repeated per-group scalar compatibility; independently check supplied
    witnesses against current verified slots. An external receipt cannot
    qualify a false negative merely by removing a positive witness.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if scalar_mode not in ("scalar","fixed_scalar"):raise ValueError("explicit scalar comparator required")
    if (type(result) is not NestedSourceIndependence or not result.support_complete
            or result.caller_exclusions!=caller_exclusions
            or result.pairwise_distinct_leaves is not pairwise_distinct_leaves
            or result.hkb_support_qualified or result.execution_permitted or result.write_permitted):
        return SourceWitnessVerification(False,"invalid_external_source_diagnostic",0)
    replay=qualify_nested_sources(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,independence_budget=independence_budget,
              caller_exclusions=caller_exclusions,pairwise_distinct_leaves=pairwise_distinct_leaves,
              mode=scalar_mode)
    m=_Meter(total_work_units-replay.work_units)
    def stop(ok,reason,n=0):return SourceWitnessVerification(ok,reason,replay.work_units+m.work,n)
    if not replay.support_complete:return stop(False,"scalar_replay:"+replay.reason)
    try:
        current=replay.base.read.nested
        external=result.base.read.nested
        m.charge(2)
        if (external.owner,external.generation,external.context,external.scope_version,external.query,
            external.selection_digest,external.law_digest)!=(current.owner,current.generation,current.context,
            current.scope_version,current.query,current.selection_digest,current.law_digest):
            return stop(False,"external_base_pin_mismatch")
        if (type(result.candidates) is not tuple or len(result.candidates)>independence_budget.max_head_groups
                or type(result.nodes) is not tuple or len(result.nodes)>independence_budget.max_witness_nodes
                or type(result.unobserved_conditional_values) is not tuple
                or len(result.unobserved_conditional_values)>4096):
            return stop(False,"external_shape")
        m.charge(len(result.candidates)+len(replay.candidates)+len(result.unobserved_conditional_values))
        supplied=tuple((c.object,c.head_group,c.head_edge_id,c.status) for c in result.candidates
                       if type(c) is SourceCandidate)
        expected=tuple((c.object,c.head_group,c.head_edge_id,c.status) for c in replay.candidates)
        if (len(supplied)!=len(result.candidates) or supplied!=expected
                or result.unobserved_conditional_values!=replay.unobserved_conditional_values):
            return stop(False,"exact_scalar_diagnostic_mismatch")
        selected=replay.base.read.selection
        m.charge(2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                         for d in selected.declarations)+len(selected.dependency_roles))
        admitted=selected.materialize(binding)
        n=_verify_witnesses(current.view,admitted,current,result.candidates,result.nodes,
                            caller_exclusions,pairwise_distinct_leaves,independence_budget,m)
        return stop(True,"current_scalar_diagnostic_and_witness_replay",n)
    except _Limit as e:return stop(False,str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return stop(False,str(e))
