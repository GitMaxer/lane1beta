"""Bounded acyclic typed intensional GOA reasoning over the current HKB Map.

Explicit HKB Laws can conditionally compose an intensional relation inside
another Law's ordered body. The query-local DAG retains actual observed leaf
receipts and separate law applications. No derived row is inserted into Map,
no geometry is produced, and no composed result claims HKB law support.
Guards are observed functional tests only; recursive/self-justifying role
cycles are refused before reading observations. Missing is open-world.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass,asdict
from hashlib import sha256
import json
from typing import Mapping

from .extraction import (EdgeRef,SlotEvidence,GraphView,SeedHit,ExtractionCost,
                         _edge)
from .proofs import Query,Receipt,MAX_WORK

MAX_LAWS=32
MAX_PATH=8
MAX_LAW_DEPTH=16
MAX_OUTPUT=4096
MAX_PREFIX_STATES=4096


@dataclass(frozen=True)
class NestedBudget:
    max_work_units:int=10000
    max_laws:int=32
    max_path_length:int=8
    max_law_depth:int=8
    max_slots:int=256
    max_rows:int=1024
    max_edges:int=1024
    max_nodes:int=512
    max_proof_nodes:int=2048
    max_relation_states:int=4096
    max_frontier:int=1024
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('nonnegative nested caps required')
        if self.max_work_units>MAX_WORK or self.max_laws>MAX_LAWS or self.max_path_length>MAX_PATH or self.max_law_depth>MAX_LAW_DEPTH:
            raise ValueError('nested hard cap')
        if any(x>MAX_OUTPUT for x in (self.max_slots,self.max_rows,self.max_edges,self.max_nodes,self.max_proof_nodes,self.max_frontier)):
            raise ValueError('nested output hard cap')
        if self.max_relation_states>MAX_WORK:raise ValueError('nested state hard cap')


@dataclass(frozen=True,order=True)
class Claim:
    subject:str
    predicate:str
    object:str


@dataclass(frozen=True)
class ProofNode:
    id:str
    kind:str  # observed | conditional_law
    claim:Claim
    receipts:tuple[Receipt,...]=()
    law:str|None=None
    children:tuple[str,...]=()
    observed_guard:str|None=None


@dataclass(frozen=True)
class NestedValue:
    object:str
    status:str  # observed | conditional
    proof_node:str


@dataclass(frozen=True)
class NestedConflict:
    subject:str
    predicate:str
    values:tuple[str,...]
    proof_nodes:tuple[str,...]
    kind:str  # observed_conflict | competing_conditional_values


@dataclass(frozen=True)
class NestedResult:
    status:str
    reason:str
    query:Query
    owner:str
    generation:str
    context:str
    scope_version:str
    law_digest:str
    expected_law_digest:str|None
    selection_digest:str|None
    view:GraphView
    values:tuple[NestedValue,...]
    nodes:tuple[ProofNode,...]
    conflicts:tuple[NestedConflict,...]
    unresolved:tuple[tuple[str,str],...]
    stale_laws:tuple[str,...]
    cycle_roles:tuple[str,...]
    work:int
    relation_states:int
    memo_hits:int
    slot_hits:int
    law_depth:int
    memoize:bool
    shared_prefix:bool
    prefix_hits:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def certificate(self):
        # Diagnostic integrity of the exact current proof DAG, not a lease.
        return _digest((self.status,self.reason,asdict(self.query),self.owner,self.generation,
                        self.context,self.scope_version,self.law_digest,self.expected_law_digest,self.selection_digest,self.view.view_digest,
                        tuple(asdict(x) for x in self.values),tuple(asdict(x) for x in self.nodes),
                        tuple(asdict(x) for x in self.conflicts),self.unresolved,self.stale_laws,
                        self.cycle_roles,self.work,self.relation_states,self.memo_hits,self.slot_hits,
                        self.law_depth,self.memoize,self.shared_prefix,self.prefix_hits,self.complete,self.execution_permitted,self.write_permitted))


class _Exhausted(Exception):pass
class _Limit(Exception):pass
class _Invalid(Exception):pass
class _Cycle(Exception):pass


def _digest(value):return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def law_declaration_digest(laws:tuple)->str:
    """Canonical declared-law pin; not an authority/completeness credential."""
    if type(laws) is not tuple or len(laws)>MAX_LAWS:raise ValueError('bounded law tuple required')
    return _digest(tuple(sorted((l.key,l.head,l.path,l.guard,l.sources,l.fit_versions) for l in laws)))


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def _name(x):return type(x) is str and 0<len(x)<=1024


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0;self.cost={k:0 for k in vars(ExtractionCost())}
    def charge(self,n=1,kind=None):
        if self.work+n>self.cap:raise _Exhausted
        self.work+=n
        if kind is not None:self.cost[kind]+=n


class _Engine:
    def __init__(self,world,query,laws,owner,context,generation,scope_version,budget,memoize,expected_law_digest,selection_digest,shared_prefix):
        self.world=world;self.query=query;self.laws=laws;self.owner=owner;self.context=context
        self.generation=generation;self.scope_version=scope_version;self.budget=budget;self.memoize=memoize
        self.expected_law_digest=expected_law_digest;self.selection_digest=selection_digest;self.shared_prefix=shared_prefix
        self.meter=_Meter(budget.max_work_units)
        self.schema={};self.by_head={};self.roles=set();self.slots={};self.groups={};self.edges=[];self.entities=set()
        self.nodes={};self.node_keys={};self.memo={};self.unresolved=set();self.conflicts={};self.stale=[];self.cycle=()
        self.relation_states=0;self.memo_hits=0;self.slot_hits=0;self.prefix_hits=0;self.law_depth=0;self.seed=False
        self.law_digest='not_validated'

    def role(self,p):
        self.meter.charge()
        if p not in self.schema:
            self.meter.charge(kind='schema_reads');r=self.world.schema.get(p)
            if r is None or type(r.functional) is not bool:raise _Invalid('unknown_or_invalid_role')
            self.schema[p]=r
        self.roles.add(p)
        return self.schema[p]

    def preflight(self):
        if self.owner is None or not _name(self.owner) or self.world.version!=self.generation or self.world.scope_versions.get(self.context,'')!=self.scope_version:
            raise _Invalid('stale_owner_generation_scope')
        if len(self.laws)>self.budget.max_laws:raise _Limit('law_budget')
        ids=set();declarations=[]
        for law in self.laws:
            self.meter.charge()
            if not _name(law.key) or law.key in ids or not _name(law.head):raise _Invalid('invalid_or_duplicate_law')
            ids.add(law.key)
            if type(law.path) is not tuple or not 1<=len(law.path)<=self.budget.max_path_length or not all(_name(p) for p in law.path):
                raise _Limit('path_shape_budget')
            if type(law.sources) is not tuple or len(law.sources)>MAX_OUTPUT or not all(_name(s) for s in law.sources):raise _Invalid('invalid_law_sources')
            if type(law.fit_versions) is not tuple or len(law.fit_versions)>MAX_OUTPUT:raise _Invalid('invalid_law_pins')
            self.meter.charge(len(law.sources))
            head=self.role(law.head);kind=head.domain
            if law.guard is not None:
                if type(law.guard) is not tuple or len(law.guard)!=2 or not all(_name(x) for x in law.guard):raise _Invalid('invalid_guard')
                if law.guard[0]==law.head:raise _Invalid('circular_guard')
                guard=self.role(law.guard[0]);self.meter.charge()
                if not guard.functional or guard.domain!=kind or self.world.entities.get(law.guard[1])!=guard.target:
                    raise _Invalid('ill_typed_observed_guard')
            for p in law.path:
                r=self.role(p)
                if r.domain!=kind:raise _Invalid('ill_typed_law_chain')
                kind=r.target
            if kind!=head.target:raise _Invalid('ill_typed_law_head')
            for pin in law.fit_versions:
                self.meter.charge()
                if type(pin) is not tuple or len(pin)!=2 or not all(_name(x) for x in pin):raise _Invalid('invalid_law_pins')
                if self.world.scope_versions.get(pin[0])!=pin[1]:self.stale.append(law.key)
            declarations.append((law.key,law.head,law.path,law.guard,law.sources,law.fit_versions))
            self.by_head.setdefault(law.head,[]).append(law)
        self.law_digest=_digest(tuple(sorted(declarations)))
        if self.expected_law_digest is not None and self.law_digest!=self.expected_law_digest:
            raise _Invalid('law_declaration_pin_mismatch')
        if self.stale:raise _Invalid('stale_declared_law')
        for h in self.by_head:self.by_head[h].sort(key=lambda l:l.key)
        # All supplied declarations must be acyclic; unrelated stale/cyclic
        # Laws may be omitted by the caller's authorized plan, not ignored here.
        color={};depths={};stack=[]
        def visit(p):
            self.meter.charge()
            if color.get(p)==1:
                self.cycle=tuple(stack[stack.index(p):]+[p]);raise _Cycle
            if color.get(p)==2:return depths[p]
            color[p]=1;stack.append(p);depth=0
            for law in self.by_head.get(p,()):
                for child in law.path:
                    self.meter.charge();depth=max(depth,1+visit(child))
            stack.pop();color[p]=2;depths[p]=depth
            if depth>self.budget.max_law_depth:raise _Limit('law_dependency_depth')
            return depth
        for pred in sorted(self.by_head):self.law_depth=max(self.law_depth,visit(pred))
        role=self.role(self.query.predicate);self.meter.charge(kind='seed_checks')
        if self.world.entities.get(self.query.subject)!=role.domain:raise _Invalid('ill_typed_query')
        if self.budget.max_nodes<1:raise _Limit('seed_node_budget')
        self.entities.add(self.query.subject);self.seed=True

    def slot(self,subject,predicate):
        self.meter.charge(kind='role_checks')
        role=self.role(predicate);self.meter.charge()
        if self.world.entities.get(subject)!=role.domain:raise _Invalid('ill_typed_relation_subject')
        key=subject,predicate
        self.meter.charge()
        if key in self.slots:
            self.slot_hits+=1;return self.slots[key],self.groups.get(key,())
        if len(self.slots)>=self.budget.max_slots:
            self.unresolved.add(key);return None,()
        self.meter.charge(kind='lookups')
        rows=self.world.lookup(self.context,subject,predicate)
        if type(rows) is not tuple:raise _Invalid('nonimmutable_lookup')
        n=len(rows)
        if n>min(self.budget.max_rows-self.meter.cost['rows_inspected'],self.budget.max_edges-len(self.edges)):
            self.meter.cost['rows_skipped_before_inspection']+=n
            slot=SlotEvidence(subject,predicate,role.functional,'truncated',())
            self.slots[key]=slot;self.unresolved.add(key);return slot,()
        # Atomic group admission: never inspect a prefix and hide conflict.
        if self.meter.work+n>self.meter.cap:
            self.meter.cost['rows_skipped_before_inspection']+=n
            self.slots[key]=SlotEvidence(subject,predicate,role.functional,'truncated',())
            self.unresolved.add(key);raise _Exhausted
        group=[]
        for row in rows:
            self.meter.charge(kind='rows_inspected')
            e=_edge(self.world,row,subject,predicate,self.context,self.scope_version,role)
            if group and group[-1].id>=e.id:raise _Invalid('noncanonical_slot_rows')
            group.append(e)
        new={e.object for e in group}-self.entities
        if len(self.entities)+len(new)>self.budget.max_nodes:
            slot=SlotEvidence(subject,predicate,role.functional,'truncated',())
            self.slots[key]=slot;self.unresolved.add(key);return slot,()
        status='missing' if not group else 'conflict' if role.functional and len({e.object for e in group})>1 else 'observed'
        slot=SlotEvidence(subject,predicate,role.functional,status,tuple(e.id for e in group))
        self.slots[key]=slot;self.groups[key]=tuple(group);self.edges.extend(group);self.entities.update(new)
        return slot,tuple(group)

    def node(self,kind,claim,receipts=(),law=None,children=(),guard=None):
        key=(kind,claim,receipts,law,children,guard)
        self.meter.charge()
        if key in self.node_keys:return self.node_keys[key]
        if len(self.nodes)>=self.budget.max_proof_nodes:raise _Limit('proof_node_budget')
        self.meter.charge(1+len(receipts)+len(children)+int(guard is not None))
        ident=_digest((kind,asdict(claim),tuple(asdict(r) for r in receipts),law,children,guard))
        n=ProofNode(ident,kind,claim,receipts,law,children,guard)
        if ident in self.nodes and self.nodes[ident]!=n:raise _Invalid('proof_digest_collision')
        self.nodes[ident]=n;self.node_keys[key]=ident;return ident

    def observed_nodes(self,subject,predicate,slot,rows):
        groups={}
        for e in rows:
            self.meter.charge();groups.setdefault(e.object,[]).append(Receipt(e.id,e.source,e.version,e.scope_version))
        out={}
        for obj,receipts in sorted(groups.items()):
            out[obj]=self.node('observed',Claim(subject,predicate,obj),tuple(receipts))
        return out

    def conflict(self,subject,predicate,values,kind):
        key=subject,predicate
        if key not in self.conflicts:
            self.meter.charge(len(values))
            self.conflicts[key]=NestedConflict(subject,predicate,tuple(sorted(values)),tuple(values[x] for x in sorted(values)),kind)

    def resolve(self,subject,predicate):
        key=subject,predicate
        self.meter.charge()
        if self.memoize and key in self.memo:
            self.memo_hits+=1;return self.memo[key]
        if self.relation_states>=self.budget.max_relation_states:raise _Limit('relation_state_budget')
        self.relation_states+=1
        slot,rows=self.slot(subject,predicate)
        complete=slot is not None and slot.status!='truncated'
        values={}
        if slot is not None and slot.status in ('observed','conflict'):
            values=self.observed_nodes(subject,predicate,slot,rows)
            if slot.status=='conflict':
                self.conflict(subject,predicate,values,'observed_conflict')
                return values,False
        # Existing observed values stay preferred as leaf witnesses, but all
        # declared competing Law alternatives are checked for functional clashes.
        laws=self.by_head.get(predicate,())
        shared=Counter();prefix_cache={};retained=0
        if self.shared_prefix and len(laws)>1:
            for law in laws:
                for depth in range(1,len(law.path)+1):
                    self.meter.charge();shared[law.path[:depth]]+=1
        for law in laws:
            self.meter.charge(2+len(law.path)+(2 if law.guard else 0))
            self.world.check(law,subject)  # actual HKB schema check per invocation
            guard=None
            if law.guard is not None:
                gp,gv=law.guard;gslot,grows=self.slot(subject,gp)
                if gslot is None or gslot.status=='truncated':complete=False;continue
                if gslot.status=='conflict':
                    gs=self.observed_nodes(subject,gp,gslot,grows)
                    self.conflict(subject,gp,gs,'observed_conflict');return values,False
                if gslot.status=='missing':continue  # unknown guard, no activation
                guards=self.observed_nodes(subject,gp,gslot,grows)
                if gv not in guards:continue  # observed guard mismatch
                guard=guards[gv]  # NEVER resolve a guard intensionally
            frontier={subject:()};prefix_closed=True
            for depth,p in enumerate(law.path,1):
                prefix=law.path[:depth];reuse=shared[prefix]>1
                if reuse:
                    self.meter.charge()
                    if prefix in prefix_cache:
                        frontier,cached_closed=prefix_cache[prefix]
                        prefix_closed&=cached_closed;complete&=cached_closed;self.prefix_hits+=1
                        if not frontier:break
                        continue
                nxt={}
                for entity in sorted(frontier):
                    self.meter.charge();children,closed=self.resolve(entity,p)
                    if self.conflicts:return values,False
                    prefix_closed&=closed;complete&=closed
                    for obj,node in sorted(children.items()):
                        self.meter.charge()
                        if obj not in nxt:nxt[obj]=(*frontier[entity],node)
                        if len(nxt)>self.budget.max_frontier:raise _Limit('law_frontier_budget')
                frontier=nxt
                if reuse and retained+len(frontier)<=MAX_PREFIX_STATES:
                    self.meter.charge();prefix_cache[prefix]=(frontier,prefix_closed);retained+=len(frontier)
                if not frontier:break
            for obj,children in sorted(frontier.items()):
                self.meter.charge()
                if len(children)!=len(law.path):continue
                derived=self.node('conditional_law',Claim(subject,predicate,obj),law=law.key,children=children,guard=guard)
                values.setdefault(obj,derived)
            role=self.role(predicate)
            if role.functional and len(values)>1:
                self.conflict(subject,predicate,values,'competing_conditional_values');return values,False
        answer=values,complete
        if self.memoize:self.memo[key]=answer
        return answer

    def finish(self,status,reason,values=None,complete=False):
        self.meter.cost['accepted_edges']=len(self.edges);self.meter.cost['accepted_nodes']=len(self.entities)
        view=GraphView(self.owner,self.generation,self.context,self.scope_version,tuple(self.edges),tuple(self.slots.values()),False,
                       'nested_intensional_view+'+reason,(SeedHit(self.query.subject,None,None),) if self.seed else (),
                       tuple(sorted(self.roles)),min(self.budget.max_nodes+1,MAX_OUTPUT+1),ExtractionCost(**self.meter.cost),False)
        output=tuple(NestedValue(obj,'observed' if self.nodes[node].kind=='observed' else 'conditional',node)
                     for obj,node in sorted((values or {}).items())) if complete and status in ('fact','conditional_derived') else ()
        return NestedResult(status,reason,self.query,self.owner,self.generation,self.context,self.scope_version,self.law_digest,self.expected_law_digest,self.selection_digest,view,
                            output,tuple(self.nodes.values()),tuple(self.conflicts[k] for k in sorted(self.conflicts)),tuple(sorted(self.unresolved)),
                            tuple(sorted(set(self.stale))),self.cycle,self.meter.work,self.relation_states,self.memo_hits,self.slot_hits,self.law_depth,self.memoize,self.shared_prefix,self.prefix_hits,complete)


def nested_reason(world,query:Query,laws:tuple,*,owner:str,context:str,
                  expected_generation:str,expected_scope_version:str,
                  budget:NestedBudget=NestedBudget(),memoize:bool=True,
                  expected_law_digest:str|None=None,selection_digest:str|None=None,
                  shared_prefix:bool=False)->NestedResult:
    """Finite query-local conditional proof DAG over explicit current Laws.

    `memoize=False` is a strong repeated nested path control: same observed
    slot cache and proof-node interning, but repeated intensional evaluation.
    No output is a verified HKB support claim or physical permission. Logical
    work charges actual map reads plus states/joins/proof operations, not wall
    time or energy. A budget/truncation never exposes a qualified value.
    Optional declaration/selection digests bind an externally verified law
    selection to the receipt; this function never authenticates catalog
    completeness from a digest. Unpinned calls are only conditional on the
    supplied declaration subset.
    """
    if not isinstance(query,Query) or not _name(query.subject) or not _name(query.predicate) or query.object is not None:
        raise ValueError('open typed relation query required')
    if type(laws) is not tuple or len(laws)>MAX_LAWS or not isinstance(budget,NestedBudget) or type(memoize) is not bool or type(shared_prefix) is not bool:
        raise ValueError('bounded nested input required')
    if not _name(context) or not _name(expected_generation) or type(expected_scope_version) is not str:
        raise ValueError('exact context/generation/scope pin required')
    if expected_law_digest is not None and not _sha(expected_law_digest):raise ValueError('invalid declared law pin')
    if selection_digest is not None and (expected_law_digest is None or not _sha(selection_digest)):
        raise ValueError('selection pin requires exact declared law pin')
    e=_Engine(world,query,laws,owner,context,expected_generation,expected_scope_version,budget,memoize,expected_law_digest,selection_digest,shared_prefix)
    try:
        e.preflight();values,closed=e.resolve(query.subject,query.predicate)
        if world.version!=expected_generation or world.scope_versions.get(context,'')!=expected_scope_version:
            return e.finish('refused','snapshot_changed')
        if e.conflicts:return e.finish('refused','functional_or_competing_path_conflict')
        if not closed or e.unresolved:return e.finish('hypothesis','unresolved_actual_slot')
        if not values:return e.finish('unknown','no_complete_conditional_or_observed_path',complete=True)
        status='fact' if all(e.nodes[n].kind=='observed' for n in values.values()) else 'conditional_derived'
        return e.finish(status,'explicit_acyclic_law_dag',values,True)
    except _Cycle:return e.finish('refused','recursive_role_cycle')
    except _Exhausted:return e.finish('budget_exhausted','nested_logical_work_limit')
    except _Limit as x:return e.finish('budget_exhausted',str(x))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as x:return e.finish('refused',str(x))


def verify_nested_replay(world,expected:NestedResult,laws:tuple,*,budget:NestedBudget)->bool:
    """Newly measured current replay, diagnostic only; not native authority."""
    if not isinstance(expected,NestedResult):return False
    fresh=nested_reason(world,expected.query,laws,owner=expected.owner,context=expected.context,
                        expected_generation=expected.generation,expected_scope_version=expected.scope_version,
                        budget=budget,memoize=expected.memoize,expected_law_digest=expected.expected_law_digest,
                        selection_digest=expected.selection_digest,shared_prefix=expected.shared_prefix)
    return fresh==expected and fresh.certificate==expected.certificate


@dataclass(frozen=True)
class NestedWitnessVerification:
    ok:bool
    reason:str
    work:int
    observed_nodes:int=0
    conditional_nodes:int=0
    # Witness validity is not completeness: replay/independent closure is
    # still required before trusting that alternatives were all considered.
    completeness_verified:bool=False
    execution_permitted:bool=False


def verify_nested_witnesses(world,result:NestedResult,laws:tuple,*,owner:str,
                            verification_budget)->NestedWitnessVerification:
    """Independently verify current leaves and lawful DAG applications only.

    This checks each delivered node, not the extractor's internal cache or
    search schedule. It does NOT certify completeness of omitted alternatives;
    use current replay or the independent finite closure oracle for that.
    """
    from .extraction import ExtractionBudget,verify_current_view
    if not isinstance(result,NestedResult) or not isinstance(verification_budget,ExtractionBudget):
        return NestedWitnessVerification(False,'invalid_input',0)
    meter=_Meter(verification_budget.max_work_units);observed=conditional=0
    def stop(ok,reason):return NestedWitnessVerification(ok,reason,meter.work,observed,conditional)
    try:
        if result.owner!=owner or result.generation!=world.version or result.scope_version!=world.scope_versions.get(result.context,''):
            return stop(False,'stale_nested_receipt')
        if len(result.nodes)>MAX_OUTPUT or len(laws)>MAX_LAWS:return stop(False,'shape_bound')
        if (result.view.owner,result.view.generation,result.view.context,result.view.scope_version)!=(result.owner,result.generation,result.context,result.scope_version):
            return stop(False,'view_pin_mismatch')
        v=verify_current_view(world,result.view,verification_budget,owner=owner)
        meter.charge(v.work_units)
        if not v.ok:return stop(False,'view_'+v.reason)
        declared={};payload=[];dependencies={}
        for law in laws:
            meter.charge(1+len(law.path)+len(law.sources)+len(law.fit_versions))
            if law.key in declared:return stop(False,'duplicate_law')
            if any(world.scope_versions.get(scope)!=pin for scope,pin in law.fit_versions):return stop(False,'stale_law_pin')
            if not 1<=len(law.path)<=MAX_PATH:return stop(False,'invalid_declared_path')
            head=world.schema[law.head];kind=head.domain;meter.charge()
            if law.guard is not None:
                if law.guard[0]==law.head:return stop(False,'circular_guard')
                g=world.schema[law.guard[0]];meter.charge(2)
                if not g.functional or g.domain!=kind or g.target!=world.entities.get(law.guard[1]):return stop(False,'invalid_declared_guard')
            for pred in law.path:
                r=world.schema[pred];meter.charge()
                if r.domain!=kind:return stop(False,'invalid_declared_chain')
                kind=r.target
            if kind!=head.target:return stop(False,'invalid_declared_head')
            dependencies.setdefault(law.head,set()).update(law.path)
            declared[law.key]=law;payload.append((law.key,law.head,law.path,law.guard,law.sources,law.fit_versions))
        # Independent bottom-up elimination on the explicit role dependency
        # graph, not the extractor's DFS/memo state.
        pending={p:set(ds)&dependencies.keys() for p,ds in dependencies.items()}
        while pending:
            meter.charge(len(pending));ready={p for p,ds in pending.items() if not ds}
            if not ready:return stop(False,'recursive_role_cycle')
            for p in ready:del pending[p]
            for ds in pending.values():meter.charge(len(ready));ds.difference_update(ready)
        if _digest(tuple(sorted(payload)))!=result.law_digest:return stop(False,'law_digest_mismatch')
        if result.expected_law_digest is not None and result.expected_law_digest!=result.law_digest:return stop(False,'law_declaration_pin_mismatch')
        if result.selection_digest is not None and (result.expected_law_digest is None or not _sha(result.selection_digest)):
            return stop(False,'invalid_selection_pin')
        slots={};edges={}
        for e in result.view.edges:meter.charge();edges[e.id]=e
        for s in result.view.slots:meter.charge();slots[s.subject,s.predicate]=s
        nodes={}
        for n in result.nodes:
            meter.charge(1+len(n.receipts)+len(n.children)+int(n.observed_guard is not None))
            if n.id in nodes:return stop(False,'duplicate_dag_node')
            ident=_digest((n.kind,asdict(n.claim),tuple(asdict(r) for r in n.receipts),n.law,n.children,n.observed_guard))
            if ident!=n.id:return stop(False,'node_digest_mismatch')
            c=n.claim
            if n.kind=='observed':
                observed+=1
                if n.law is not None or n.children or n.observed_guard is not None:return stop(False,'observed_node_has_law')
                slot=slots.get((c.subject,c.predicate))
                if slot is None or slot.status not in ('observed','conflict'):return stop(False,'missing_leaf_slot')
                if result.status in ('fact','conditional_derived') and slot.status!='observed':return stop(False,'positive_conflicting_leaf')
                exact=[]
                for eid in slot.edge_ids:
                    meter.charge();e=edges[eid]
                    if e.object==c.object:exact.append(Receipt(e.id,e.source,e.version,e.scope_version))
                if not exact or tuple(exact)!=n.receipts:return stop(False,'leaf_receipt_mismatch')
            elif n.kind=='conditional_law':
                conditional+=1
                law=declared.get(n.law)
                if n.receipts or law is None or law.head!=c.predicate or len(n.children)!=len(law.path):return stop(False,'invalid_law_node')
                meter.charge(2+len(law.path)+(2 if law.guard else 0));world.check(law,c.subject)
                subject=c.subject
                for predicate,child_id in zip(law.path,n.children):
                    meter.charge();child=nodes.get(child_id)
                    if child is None or child.claim.subject!=subject or child.claim.predicate!=predicate:return stop(False,'invalid_ordered_child')
                    subject=child.claim.object
                if subject!=c.object:return stop(False,'law_endpoint_mismatch')
                if law.guard is None:
                    if n.observed_guard is not None:return stop(False,'unexpected_guard')
                else:
                    g=nodes.get(n.observed_guard)
                    if g is None or g.kind!='observed' or g.claim!=Claim(c.subject,*law.guard):return stop(False,'guard_not_observed')
            else:return stop(False,'unknown_node_kind')
            nodes[n.id]=n
        if result.values and not result.complete:return stop(False,'incomplete_positive_output')
        if len({v.object for v in result.values})!=len(result.values):return stop(False,'duplicate_output_value')
        if world.schema[result.query.predicate].functional and len(result.values)>1:return stop(False,'functional_output_conflict')
        for value in result.values:
            meter.charge();n=nodes.get(value.proof_node)
            if n is None or n.claim!=Claim(result.query.subject,result.query.predicate,value.object) or value.status!=('observed' if n.kind=='observed' else 'conditional'):
                return stop(False,'output_node_mismatch')
        return stop(True,'current_witness_dag_only')
    except _Exhausted:return stop(False,'verification_work_limit')
    except (ValueError,TypeError,KeyError,AttributeError):return stop(False,'malformed_nested_receipt')
