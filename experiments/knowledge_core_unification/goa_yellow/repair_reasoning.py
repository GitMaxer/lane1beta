"""Bounded query-local functional-slot repair hypotheses, acyclic HKB laws.

Each conflicting observed functional slot chooses one existing logical
value, retaining every actual matching source row. No HKB mutation,
source weighting, negation, or independent support claim. Adaptive repair
cylinders partition the finite product of all reached conflict slots. Only
complete coverage without unresolved derived conflicts allows a conditional
invariant across these local repair hypotheses; never a factual assertion.
"""
from collections import defaultdict
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
from math import prod
import json
from .proofs import Query,Receipt,MAX_WORK
from .law_catalog import CatalogBudget,select_laws_scan,verify_selection_scan
from .extraction import _edge

@dataclass(frozen=True)
class RepairBudget:
    max_work_units:int=100000
    max_laws:int=32
    max_slots:int=512
    max_rows:int=4096
    max_conflict_slots:int=16
    max_choices_per_slot:int=64
    max_repairs:int=1024
    max_values:int=4096
    max_proof_nodes:int=8192
    max_states:int=32768
    max_cache_entries:int=4096
    max_cache_items:int=32768
    max_case_values:int=65536
    max_law_depth:int=16
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_work_units>MAX_WORK or self.max_laws>32 or self.max_slots>4096 or self.max_rows>16384 or self.max_conflict_slots>32 or self.max_choices_per_slot>128 or self.max_repairs>8192 or self.max_values>16384 or self.max_proof_nodes>32768 or self.max_states>262144 or self.max_cache_entries>16384 or self.max_cache_items>262144 or self.max_case_values>262144 or self.max_law_depth>16:raise ValueError('hard cap')

@dataclass(frozen=True,order=True)
class Choice:
    subject:str
    predicate:str
    object:str

@dataclass(frozen=True)
class SlotEvidence:
    subject:str
    predicate:str
    functional:bool
    groups:tuple[tuple[str,tuple[Receipt,...]],...]
    @property
    def conflict(self):return self.functional and len(self.groups)>1

@dataclass(frozen=True)
class RepairNode:
    id:int
    subject:str
    predicate:str
    object:str
    kind:str
    receipts:tuple[Receipt,...]=()
    law:str|None=None
    children:tuple[int,...]=()
    guard:int|None=None

@dataclass(frozen=True)
class RepairCase:
    choices:tuple[Choice,...]
    status:str
    values:tuple[tuple[str,int],...]
    conflict:tuple[str,str,tuple[tuple[str,int],...]]|None
    missing:tuple[tuple[str,str],...]
    multiplicity:int=0

@dataclass(frozen=True)
class RepairAnalysis:
    status:str
    reason:str
    query:Query
    pin:object
    selection:object|None
    slots:tuple[SlotEvidence,...]
    nodes:tuple[RepairNode,...]
    cases:tuple[RepairCase,...]
    invariant:tuple[str,...]
    alternatives:tuple[str,...]
    repair_assignments:int
    covered_assignments:int
    work:int
    rows:int
    states:int
    attempts:int
    cross_hits:int
    cross_cache_entries:int
    cross_cache_items:int
    complete:bool
    shared:bool
    indexed:bool
    fixed_choices:tuple[Choice,...]=()
    explicit_slots:tuple[tuple[str,str],...]=()
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class _Sub:
    values:tuple[tuple[str,int],...]
    dependencies:tuple[Choice,...]
    missing:tuple[tuple[str,str],...]
    conflict:tuple[str,str,tuple[tuple[str,int],...]]|None=None

class _Stop(Exception):pass
class _Refuse(Exception):pass
class _Branch(Exception):
    def __init__(self,key,values):self.key,self.values=key,values

class _Repair:
    def __init__(self,binding,world,pin,query,laws,budget,catalog_budget,shared,indexed=False):
        self.binding,self.world,self.pin,self.q,self.laws,self.b,self.cb,self.shared,self.indexed=binding,world,pin,query,laws,budget,catalog_budget,shared,indexed
        self.work=self.rows=self.states=self.attempts=self.cross_hits=self.cache_entries=0;self.cache_items=self.case_values=0;self.selection=None;self.by=defaultdict(list);self.slots={};self.conflicts={};self.nodes=[];self.intern={};self.cases=[];self.cross=defaultdict(list);self.cross_index=defaultdict(dict)
    def charge(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Stop('work_limit')
        self.work+=n
    def state(self,n=1):
        self.charge(n)
        if n>self.b.max_states-self.states:raise _Stop('state_limit')
        self.states+=n
    def preflight(self):
        if type(self.q) is not Query or self.q.object is not None:raise _Refuse('set_query_required')
        sel=select_laws_scan(self.binding,self.world,self.laws,self.pin,self.q.predicate,replace(self.cb,max_work_units=min(self.cb.max_work_units,self.b.max_work_units-self.work),max_selected_laws=min(self.cb.max_selected_laws,self.b.max_laws),max_dependency_depth=min(self.cb.max_dependency_depth,self.b.max_law_depth)))
        self.charge(sel.work_units);self.selection=sel
        if sel.status=='deferred':raise _Stop(sel.reason)
        if sel.status!='selected' or not sel.complete:raise _Refuse(sel.reason)
        self.charge(1+len(sel.declarations)+sum(len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in sel.declarations))
        for law in sel.materialize(self.binding):self.by[law.head].append(law)
        role=self.world.schema[self.q.predicate]
        if self.world.entities.get(self.q.subject)!=role.domain:raise _Refuse('ill_typed_query')
    def slot(self,key):
        self.state()
        if key in self.slots:return self.slots[key]
        if len(self.slots)>=self.b.max_slots:raise _Stop('slot_limit')
        a,p=key;role=self.world.schema[p]
        if self.world.entities.get(a)!=role.domain:raise _Refuse('slot_type')
        self.charge();rows=self.world.lookup(self.pin.context,a,p)
        if type(rows) is not tuple:raise _Refuse('invalid_lookup')
        if len(rows)>self.b.max_rows-self.rows:raise _Stop('row_limit')
        self.charge(len(rows));group={};previous=None
        for row in rows:
            ed=_edge(self.world,row,a,p,self.pin.context,self.pin.scope_version,role)
            if previous is not None and ed.id<=previous:raise _Refuse('noncanonical_slot_rows')
            previous=ed.id;group.setdefault(ed.object,[]).append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
        self.rows+=len(rows);self.charge(len(group)*(1+len(group).bit_length()));e=SlotEvidence(a,p,role.functional,tuple((v,tuple(group[v])) for v in sorted(group)));self.slots[key]=e
        if e.conflict:
            if len(self.conflicts)>=self.b.max_conflict_slots or len(e.groups)>self.b.max_choices_per_slot:raise _Stop('conflict_slot_or_choice_limit')
            self.conflicts[key]=tuple(v for v,_ in e.groups)
        return e
    def observed(self,key,assignment,deps,missing):
        e=self.slot(key)
        if not e.groups:missing.add(key);return ()
        if not e.conflict:return e.groups
        if key not in assignment:raise _Branch(key,self.conflicts[key])
        v=assignment[key];deps.add(Choice(*key,v));self.charge(len(e.groups))
        for obj,rs in e.groups:
            if obj==v:return ((obj,rs),)
        raise _Refuse('invalid_repair_choice')
    def node(self,key,obj,kind,receipts=(),law=None,children=(),guard=None):
        self.state(1+len(receipts)+len(children)+int(guard is not None));k=(key,obj,kind,receipts,law,children,guard)
        if k in self.intern:return self.intern[k]
        if len(self.nodes)>=self.b.max_proof_nodes:raise _Stop('proof_limit')
        i=len(self.nodes);self.nodes.append(RepairNode(i,*key,obj,kind,receipts,law,children,guard));self.intern[k]=i;return i
    def resolve(self,key,assignment,local,depth=0):
        self.state()
        if depth>self.b.max_law_depth:raise _Stop('law_depth_limit')
        if key in local:return local[key]
        cacheable=self.shared and (not self.indexed or key!=(self.q.subject,self.q.predicate))
        if cacheable:
            if self.indexed:
                for signature,bucket in self.cross_index.get(key,{}).items():
                    self.charge(1+len(signature));projection=tuple(assignment.get(k) for k in signature)
                    if None in projection:continue
                    r=bucket.get(projection)
                    if r is not None:self.cross_hits+=1;local[key]=r;return r
            else:
                for r in self.cross.get(key,()):
                    self.charge(1+len(r.dependencies))
                    if all(assignment.get((c.subject,c.predicate))==c.object for c in r.dependencies):
                        self.cross_hits+=1;local[key]=r;return r
        deps=set();missing=set();values={};a,p=key
        def finish(conflict=None):
            self.charge(len(values)*(1+len(values).bit_length())+len(deps)*(1+len(deps).bit_length())+len(missing)*(1+len(missing).bit_length()))
            r=_Sub(tuple(sorted(values.items())),tuple(sorted(deps)),tuple(sorted(missing)),conflict);local[key]=r
            items=1+len(r.dependencies)+len(r.values)+len(r.missing)+(len(r.conflict[2]) if r.conflict else 0)+(2*len(r.dependencies) if self.indexed else 0)
            if cacheable and self.cache_entries<self.b.max_cache_entries and items<=self.b.max_cache_items-self.cache_items:
                if self.indexed:
                    self.charge(1+2*len(r.dependencies));signature=tuple((c.subject,c.predicate) for c in r.dependencies);projection=tuple(c.object for c in r.dependencies);bucket=self.cross_index[key].setdefault(signature,{})
                    if projection not in bucket:self.charge(items);bucket[projection]=r;self.cache_entries+=1;self.cache_items+=items
                else:self.charge(items);self.cross[key].append(r);self.cache_entries+=1;self.cache_items+=items
            return r
        def put(v,i):
            if v not in values and len(values)>=self.b.max_values:raise _Stop('value_limit')
            values.setdefault(v,i)
        for v,rs in self.observed(key,assignment,deps,missing):put(v,self.node(key,v,'observed_in_repair',rs))
        for law in self.by.get(p,()):
            self.state(1+len(law.path)+int(law.guard is not None));self.world.check(law,a);g=None
            if law.guard:
                gp,gv=law.guard;guards=dict(self.observed((a,gp),assignment,deps,missing));self.charge(len(guards))
                if gv not in guards:continue
                g=self.node((a,gp),gv,'observed_in_repair',guards[gv])
            front={a:()}
            for pred in law.path:
                nxt={}
                for u,path in front.items():
                    child=self.resolve((u,pred),assignment,local,depth+1)
                    self.charge(len(child.dependencies)+len(child.missing));deps.update(child.dependencies);missing.update(child.missing)
                    if child.conflict is not None:return finish(child.conflict)
                    for v,i in child.values:
                        self.state()
                        if v not in nxt:
                            if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                            self.charge(len(path)+1);nxt[v]=path+(i,)
                front=nxt
                if not front:break
            for v,path in front.items():
                self.state()
                if v not in values:put(v,self.node(key,v,'conditional_law',law=law.key,children=path,guard=g))
            if self.world.schema[p].functional and len(values)>1:
                self.charge(len(values)*(1+len(values).bit_length()));return finish((a,p,tuple(sorted(values.items()))))
        return finish()
    def enumerate(self,assignment):
        self.state();self.attempts+=1
        try:r=self.resolve((self.q.subject,self.q.predicate),assignment,{})
        except _Branch as branch:
            # Adaptive complete partition: every current actual choice explored,
            # no probability or source preference. Same slot choice correlated.
            for v in branch.values:
                self.state();assignment[branch.key]=v;self.enumerate(assignment);del assignment[branch.key]
            return
        if len(self.cases)>=self.b.max_repairs:raise _Stop('repair_limit')
        nvalues=len(r.values)+(len(r.conflict[2]) if r.conflict else 0)
        if nvalues>self.b.max_case_values-self.case_values:raise _Stop('case_value_limit')
        self.case_values+=nvalues
        self.charge(len(assignment)*(1+len(assignment).bit_length())+len(r.values)+len(r.missing))
        c=tuple(sorted(Choice(*k,v) for k,v in assignment.items()));status='derived_conflict' if r.conflict is not None else 'conditional' if r.values else 'unknown'
        self.cases.append(RepairCase(c,status,() if r.conflict is not None else r.values,r.conflict,r.missing))
    def run(self):
        complete=False;slots=();nodes=();cases=();invariant=alternatives=();total=covered=0
        try:
            self.preflight();self.enumerate({})
            # Branch cylinders cover full Cartesian product over all conflicts
            # discovered in any branch; unqueried slots are don't-care choices.
            self.charge(len(self.conflicts));total=prod(len(vs) for vs in self.conflicts.values());union=set();inter=None;bad=False;weighted=[]
            for c in self.cases:
                self.state(len(self.conflicts)+len(c.choices)+len(c.values)+1);keys={(x.subject,x.predicate) for x in c.choices};mult=prod(len(vs) for k,vs in self.conflicts.items() if k not in keys);covered+=mult;weighted.append(replace(c,multiplicity=mult))
                vals={v for v,_ in c.values}
                for v in vals:
                    if v not in union and len(union)>=self.b.max_values:raise _Stop('union_value_limit')
                    union.add(v)
                inter=vals.copy() if inter is None else inter&vals;bad|=c.status=='derived_conflict'
            if covered!=total:raise _Refuse('repair_coverage_mismatch')
            invariant=tuple(sorted(inter or ())) if not bad else ();alternatives=tuple(sorted(union-set(invariant)))
            self.charge(len(self.slots)*(1+len(self.slots).bit_length())+len(self.nodes)+len(weighted)+len(union)*(1+len(union).bit_length()))
            slots=tuple(self.slots[k] for k in sorted(self.slots));nodes=tuple(self.nodes);cases=tuple(weighted);complete=True
            status='repair_conflict_hypothesis' if bad else 'invariant_conditional' if invariant else 'alternatives' if alternatives else 'unknown';reason='complete_local_repair_cylinders_not_HKB_truth'
        except _Stop as e:status='hypothesis';reason=str(e);invariant=alternatives=();total=covered=0
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError,RecursionError) as e:status='refused';reason=str(e);invariant=alternatives=();total=covered=0
        return RepairAnalysis(status,reason,self.q,self.pin,self.selection,slots,nodes,cases,invariant,alternatives,total,covered,self.work,self.rows,self.states,self.attempts,self.cross_hits,self.cache_entries,self.cache_items,complete,self.shared,self.indexed)

def analyze_repairs(binding,world,pin,query,laws,*,budget=RepairBudget(),catalog_budget=CatalogBudget(),shared=False,indexed=False):
    if type(shared) is not bool or type(indexed) is not bool or indexed and not shared:raise ValueError('invalid cache mode')
    return _Repair(binding,world,pin,query,laws,budget,catalog_budget,shared,indexed).run()

@dataclass(frozen=True)
class RepairVerification:
    ok:bool
    reason:str
    work:int
    completeness_checked:bool=False

@dataclass(frozen=True)
class _SetSub:
    values:tuple[str,...]
    dependencies:tuple[Choice,...]
    missing:tuple[tuple[str,str],...]
    conflict:tuple[str,str,tuple[str,...]]|None=None

def _partition_certificate(e,slots,cases,by,query,*,fixed=(),explicit=()):
    """Independent exact case partition + current set-only acyclic closure.

    Case cylinders are checked structurally as a complete decision tree,
    then each leaf assignment is evaluated once from actual validated slots.
    No producer witness construction or partial branch-attempt reruns.
    """
    if not cases:raise _Refuse('no_repair_cases')
    assignments=[];keysets=[]
    for c in cases:
        e.state(1+len(c.choices));d={(x.subject,x.predicate):x.object for x in c.choices};assignments.append(d);keysets.append(set(d))
    def cover(indices,used):
        e.state()
        if not indices:raise _Refuse('missing_repair_branch')
        common=None
        for i in indices:
            e.state(len(keysets[i])+1);remaining=keysets[i]-used
            if not remaining:
                if len(indices)==1:return
                raise _Refuse('overlapping_repair_cylinders')
            common=remaining if common is None else common&remaining
        if not common:raise _Refuse('nonpartitioned_repair_cylinders')
        e.charge(len(common));key=min(common);sig=slots.get(key)
        if sig is None or not sig.conflict:raise _Refuse('partition_choice_not_conflict')
        groups={v:[] for v,_ in sig.groups};e.charge(len(groups))
        for i in indices:
            e.state();groups[assignments[i][key]].append(i)
        for ids in groups.values():e.charge(len(used)+1);cover(ids,used|{key})
    e.charge(len(cases)+len(fixed));cover(list(range(len(cases))),{(c.subject,c.predicate) for c in fixed})
    byhead=defaultdict(list)
    for l in by.values():byhead[l.head].append(l)
    for ls in byhead.values():e.charge(len(ls)*(1+len(ls).bit_length()));ls.sort(key=lambda l:l.key)
    used_slots=set(explicit);cache=defaultdict(dict);entries=items=0
    def evaluate(key,assignment,local,depth=0):
        nonlocal entries,items
        e.state()
        if depth>e.b.max_law_depth:raise _Stop('law_depth_limit')
        if key in local:return local[key]
        cacheable=key!=(query.subject,query.predicate)
        if cacheable:
            for signature,bucket in cache.get(key,{}).items():
                e.charge(1+len(signature));projection=tuple(assignment.get(k) for k in signature)
                if None not in projection and projection in bucket:local[key]=bucket[projection];return local[key]
        deps=set();missing=set();values=set();a,p=key
        def obs(k):
            e.state();s=slots.get(k)
            if s is None:raise _Refuse('omitted_demanded_slot')
            used_slots.add(k)
            if not s.groups:missing.add(k);return ()
            if not s.conflict:e.charge(len(s.groups));return tuple(v for v,_ in s.groups)
            v=assignment.get(k);e.charge(len(s.groups))
            if v is None or v not in {x for x,_ in s.groups}:raise _Refuse('required_repair_choice_omitted')
            deps.add(Choice(*k,v));return (v,)
        def finish(conflict=None):
            nonlocal entries,items
            e.charge(len(values)*(1+len(values).bit_length())+len(deps)*(1+len(deps).bit_length())+len(missing)*(1+len(missing).bit_length()))
            r=_SetSub(tuple(sorted(values)),tuple(sorted(deps)),tuple(sorted(missing)),conflict);local[key]=r
            size=1+3*len(r.dependencies)+len(r.values)+len(r.missing)+(len(r.conflict[2]) if r.conflict else 0)
            if cacheable and entries<e.b.max_cache_entries and size<=e.b.max_cache_items-items:
                e.charge(size);signature=tuple((c.subject,c.predicate) for c in r.dependencies);projection=tuple(c.object for c in r.dependencies);bucket=cache[key].setdefault(signature,{})
                if projection not in bucket:bucket[projection]=r;entries+=1;items+=size
            return r
        for v in obs(key):
            if len(values)>=e.b.max_values:raise _Stop('value_limit')
            values.add(v)
        for law in byhead[p]:
            e.state(1+len(law.path)+int(law.guard is not None));e.world.check(law,a)
            if law.guard and law.guard[1] not in obs((a,law.guard[0])):continue
            # Ordered dict frontier only to reproduce conservative first
            # conflict semantics; no paths or proof nodes are constructed.
            front={a:None}
            for pred in law.path:
                nxt={}
                for u in front:
                    child=evaluate((u,pred),assignment,local,depth+1);e.charge(len(child.dependencies)+len(child.missing));deps.update(child.dependencies);missing.update(child.missing)
                    if child.conflict is not None:return finish(child.conflict)
                    for v in child.values:
                        e.state()
                        if v not in nxt and len(nxt)>=e.b.max_values:raise _Stop('frontier_limit')
                        nxt[v]=None
                front=nxt
                if not front:break
            for v in front:
                e.state()
                if v not in values and len(values)>=e.b.max_values:raise _Stop('value_limit')
                values.add(v)
            if e.world.schema[p].functional and len(values)>1:
                e.charge(len(values)*(1+len(values).bit_length()));return finish((a,p,tuple(sorted(values))))
        return finish()
    for c,assignment in zip(cases,assignments):
        e.state();r=evaluate((query.subject,query.predicate),assignment,{})
        conf=None if c.conflict is None else (*c.conflict[:2],tuple(v for v,_ in c.conflict[2]))
        expected='derived_conflict' if r.conflict is not None else 'conditional' if r.values else 'unknown'
        e.charge(len(r.dependencies)+len(r.missing)+len(r.values))
        if c.status!=expected or conf!=r.conflict or c.missing!=r.missing or set(c.choices)!=(set(r.dependencies)|set(fixed)) or (r.conflict is None and tuple(v for v,_ in c.values)!=r.values):raise _Refuse('complete_leaf_closure_mismatch')
    e.charge(len(slots))
    if used_slots!=slots.keys():raise _Refuse('extraneous_or_omitted_demanded_slot')

def verify_repair_analysis(binding,world,laws,result,*,pin,query,budget=RepairBudget(),catalog_budget=CatalogBudget(),completeness=True,completeness_mode='replay',_expected_fixed=None,_expected_explicit=None):
    """Independent current catalog/row/witness checks and optional full replay.

    Witness checks alone cannot prove all repair cylinders/alternatives;
    complete mode uses strong enumerate-and-recompute without cross cache.
    """
    if completeness_mode not in ('replay','partition'):raise ValueError('invalid completeness mode')
    e=_Repair(binding,world,pin,query,laws,budget,catalog_budget,False)
    try:
        if type(result) is not RepairAnalysis or type(query) is not Query or query.object is not None or not result.complete or result.pin!=pin or result.query!=query or type(result.shared) is not bool or type(result.indexed) is not bool or result.indexed and not result.shared or result.hkb_support or result.execution_permitted or result.write_permitted:raise _Refuse('invalid_result')
        fixed=() if _expected_fixed is None else _expected_fixed;explicit=() if _expected_explicit is None else _expected_explicit
        if result.fixed_choices!=fixed or result.explicit_slots!=explicit:raise _Refuse('conditioned_analysis_requires_exact_hypothesis')
        if (fixed or explicit) and completeness_mode!='partition':raise _Refuse('conditioned_requires_partition_certificate')
        if len(result.slots)>budget.max_slots or len(result.nodes)>budget.max_proof_nodes or len(result.cases)>budget.max_repairs:raise _Stop('result_shape_limit')
        v=verify_selection_scan(binding,world,laws,pin,result.selection,expected_predicate=query.predicate,budget=replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,budget.max_work_units),max_selected_laws=min(catalog_budget.max_selected_laws,budget.max_laws),max_dependency_depth=min(catalog_budget.max_dependency_depth,budget.max_law_depth)))
        e.charge(v.work_units)
        if not v.ok:raise _Refuse(v.reason)
        e.charge(len(result.selection.declarations)+sum(len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in result.selection.declarations));by={l.key:l for l in result.selection.materialize(binding)}
        slots={}
        for s in result.slots:
            if type(s) is not SlotEvidence:raise _Refuse('slot_type')
            key=s.subject,s.predicate;e.state()
            if key in slots or e.slot(key)!=s:raise _Refuse('current_slot_mismatch')
            slots[key]=s
        node_deps=[]
        for i,n in enumerate(result.nodes):
            if type(n) is not RepairNode or n.id!=i:raise _Refuse('node_id')
            e.state(1+len(n.receipts)+len(n.children));role=world.schema[n.predicate]
            if world.entities.get(n.subject)!=role.domain or world.entities.get(n.object)!=role.target:raise _Refuse('node_type')
            deps={}
            if n.kind=='observed_in_repair':
                s=slots.get((n.subject,n.predicate))
                if s is None:raise _Refuse('observed_receipt_mismatch')
                e.charge(len(s.groups))
                if n.law is not None or n.children or n.guard is not None or not n.receipts or dict(s.groups).get(n.object)!=n.receipts:raise _Refuse('observed_receipt_mismatch')
                if s.conflict:deps[n.subject,n.predicate]=n.object
            elif n.kind=='conditional_law':
                l=by.get(n.law)
                if l is None or l.head!=n.predicate or len(n.children)!=len(l.path) or n.receipts:raise _Refuse('law_shape')
                e.charge(1+len(l.path)+int(l.guard is not None));world.check(l,n.subject);current=n.subject
                for p,j in zip(l.path,n.children):
                    if type(j) is not int or not 0<=j<i:raise _Refuse('cyclic_or_bad_child')
                    c=result.nodes[j]
                    if c.subject!=current or c.predicate!=p:raise _Refuse('path_mismatch')
                    current=c.object
                if current!=n.object:raise _Refuse('endpoint_mismatch')
                if l.guard:
                    j=n.guard
                    if type(j) is not int or not 0<=j<i:raise _Refuse('guard_id')
                    g=result.nodes[j]
                    if g.kind!='observed_in_repair' or (g.subject,g.predicate,g.object)!=(n.subject,*l.guard):raise _Refuse('guard_witness')
                elif n.guard is not None:raise _Refuse('unexpected_guard')
                for j in (*n.children,*((n.guard,) if n.guard is not None else ())):
                    e.state(len(node_deps[j]))
                    for key,obj in node_deps[j].items():
                        if key in deps and deps[key]!=obj:raise _Refuse('cross_repair_witness_mix')
                        deps[key]=obj
            else:raise _Refuse('node_kind')
            e.state(len(deps));node_deps.append(deps)
        fixed_map={(c.subject,c.predicate):c.object for c in fixed};e.charge(len(fixed)+len(explicit))
        if len(fixed_map)!=len(fixed) or any(k not in slots for k in explicit):raise _Refuse('explicit_hypothesis_slot_missing')
        for k,v in fixed_map.items():
            if k not in slots or not slots[k].conflict or v not in dict(slots[k].groups):raise _Refuse('fixed_choice_not_current')
            e.charge(len(slots[k].groups))
        total=prod(len(s.groups) for k,s in slots.items() if s.conflict and k not in fixed_map);covered=0;union=set();inter=None;any_bad=False;case_keys=set();case_values=0
        for c in result.cases:
            if type(c) is not RepairCase or len(c.choices)>budget.max_conflict_slots:raise _Refuse('case_shape')
            e.state(1+len(c.choices)+len(c.values)+len(c.missing));nv=len(c.values)+(len(c.conflict[2]) if c.conflict else 0)
            if nv>budget.max_case_values-case_values:raise _Stop('case_value_limit')
            case_values+=nv;chosen={};previous=None
            for ch in c.choices:
                key=(ch.subject,ch.predicate);s=slots.get(key)
                if type(ch) is not Choice or (previous is not None and ch<=previous) or key in chosen or s is None or not s.conflict or ch.object not in dict(s.groups):raise _Refuse('invalid_case_choice')
                e.charge(len(s.groups));chosen[key]=ch.object;previous=ch
            e.charge(len(fixed_map))
            if any(chosen.get(k)!=v for k,v in fixed_map.items()):raise _Refuse('fixed_choice_omitted_or_changed')
            if c.choices in case_keys:raise _Refuse('duplicate_case')
            case_keys.add(c.choices);e.charge(len(slots));mult=prod(len(s.groups) for k,s in slots.items() if s.conflict and k not in chosen)
            if type(c.multiplicity) is not int or c.multiplicity!=mult:raise _Refuse('case_multiplicity')
            covered+=mult
            if c.conflict is not None:
                a,p,vs=c.conflict;s=world.schema[p]
                if not s.functional or len(vs)<2 or c.values or c.status!='derived_conflict':raise _Refuse('conflict_witness_shape')
                any_bad=True;roots=vs;want=(a,p)
            else:
                if c.status!=('conditional' if c.values else 'unknown'):raise _Refuse('case_status')
                roots=c.values;want=(query.subject,query.predicate)
            seen_values=set();stack=[]
            for val,j in roots:
                e.state()
                if val in seen_values or type(j) is not int or not 0<=j<len(result.nodes):raise _Refuse('root_witness_id')
                n=result.nodes[j]
                if (n.subject,n.predicate,n.object)!=(*want,val):raise _Refuse('root_witness_mismatch')
                seen_values.add(val);stack.append(j)
            # Precomputed DAG dependency sets are exact; a branch must
            # satisfy all conflicting observations in each root witness.
            for j in stack:
                e.state(len(node_deps[j]))
                if any(chosen.get(k)!=v for k,v in node_deps[j].items()):raise _Refuse('cross_repair_witness_mix')
            for key in c.missing:
                if key not in slots or slots[key].groups:raise _Refuse('missing_slot_mismatch')
            vals={v for v,_ in c.values};e.charge(len(vals))
            for v in vals:
                if v not in union and len(union)>=budget.max_values:raise _Stop('union_value_limit')
                union.add(v)
            inter=vals.copy() if inter is None else inter&vals
        inv=tuple(sorted(inter or ())) if not any_bad else ();alt=tuple(sorted(union-set(inv)))
        if covered!=total or result.repair_assignments!=total or result.covered_assignments!=covered or result.invariant!=inv or result.alternatives!=alt:raise _Refuse('coverage_or_output_mismatch')
        expected='repair_conflict_hypothesis' if any_bad else 'invariant_conditional' if inv else 'alternatives' if alt else 'unknown'
        if result.status!=expected:raise _Refuse('analysis_status')
        if completeness and completeness_mode=='partition':
            _partition_certificate(e,slots,result.cases,by,query,fixed=fixed,explicit=explicit)
        elif completeness:
            replay=analyze_repairs(binding,world,pin,query,laws,budget=replace(budget,max_work_units=budget.max_work_units-e.work),catalog_budget=catalog_budget,shared=False);e.charge(replay.work)
            if not replay.complete:raise _Stop('independent_repair_replay_incomplete')
            def semantics(x):
                return (x.status,x.invariant,x.alternatives,x.repair_assignments,x.covered_assignments,x.slots,tuple((c.choices,c.status,tuple(v for v,_ in c.values),None if c.conflict is None else (*c.conflict[:2],tuple(v for v,_ in c.conflict[2])),c.missing,c.multiplicity) for c in x.cases))
            if semantics(replay)!=semantics(result):raise _Refuse('complete_repair_replay_mismatch')
        return RepairVerification(True,('current_witnesses_and_independent_leaf_closure' if completeness_mode=='partition' else 'current_witnesses_and_complete_repair_replay') if completeness else 'current_witnesses_only',e.work,completeness)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return RepairVerification(False,str(ex),e.work,False)

@dataclass(frozen=True)
class CertifiedRepairAnalysis:
    status:str
    reason:str
    result:RepairAnalysis|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

def certified_repair_analysis(binding,world,pin,query,laws,*,total_work_units,budget=RepairBudget(),catalog_budget=CatalogBudget(),shared=False,indexed=False,completeness_mode='replay'):
    """Pooled analysis plus independent current proof/complete repair replay."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=analyze_repairs(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget,shared=shared,indexed=indexed)
    if not r.complete:return CertifiedRepairAnalysis(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_repair_analysis(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,completeness_mode=completeness_mode)
    if not v.ok:return CertifiedRepairAnalysis('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return CertifiedRepairAnalysis(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)
