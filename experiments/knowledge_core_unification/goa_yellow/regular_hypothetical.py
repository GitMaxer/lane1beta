"""Finite explicit hypothetical right-regular completion (no HKB mutation).

Caller supplies the finite typed proposal universe, not an external source or
possible-world universe. Proposal IDs never become Fact IDs/source groups.
Actual current complete right-regular closure is independently certified
first. We seek inclusion-minimal proposal masks yielding absent target via
a grounded declared conditional path. Direct root target proposal is refused
to prevent tautological/cyclic self-proof. All current actual law fit pins
remain unchanged; a proposed edit of a relevant fit scope requires external
law requalification before any real future inference.

Positive relaxed minimal masks are filtered by strict complete overlay
conflict validation. Addition cannot repair a functional conflict: a
conflicting reachable guard remains reachable along prior valid edges, or
an earlier new conflict itself refuses. Thus an invalid smaller positive
mask has no valid superset. Every valid inclusion-minimal completion is a
minimal relaxed positive mask. Independent reverse support closure verifies
the entire positive antichain; independent literal strict overlay closure
and ordered witness replay requalify each minimal candidate. No partial
completion family is returned on budget/shape exhaustion.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from itertools import combinations
from .proofs import Query,Receipt,MAX_WORK
from .regular_recursive import (regular_recursive,verify_regular,ProductState)
from .recursive_reasoning import (RecursiveBudget,_Stop,_Refuse,_actual_local_types,
    _canonical_local_role,_require_local_fact)
from .law_catalog import CatalogBudget,CatalogPin
from .hkb_direct import HKBReadBinding,_binding_current
from .extraction import _edge

@dataclass(frozen=True)
class Proposal:
    id:str
    subject:str
    predicate:str
    object:str
    # ID is only an explicit caller hypothesis label, never a source receipt.

@dataclass(frozen=True)
class HypotheticalBudget:
    max_proposals:int=64
    max_masks_per_bucket:int=1024
    max_symbolic_states:int=65536
    max_product_states:int=8192
    max_prefix_entries:int=32768
    max_rows:int=16384
    max_slots:int=4096
    max_plans:int=2048
    max_rank:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()) or self.max_proposals>64 or self.max_masks_per_bucket>4096 or self.max_symbolic_states>262144 or self.max_product_states>32768 or self.max_prefix_entries>131072 or self.max_rows>16384 or self.max_slots>4096 or self.max_plans>4096 or self.max_rank>4096:
            raise ValueError('bounded hypothetical completion limits')

@dataclass(frozen=True)
class HypotheticalHop:
    subject:str
    predicate:str
    object:str
    actual_receipts:tuple[Receipt,...]=()
    proposal_id:str|None=None

@dataclass(frozen=True)
class HypotheticalStep:
    state:ProductState
    law:str|None
    guard:HypotheticalHop|None
    hops:tuple[HypotheticalHop,...]
    tail:ProductState|None
    observed_seed:HypotheticalHop|None=None

@dataclass(frozen=True)
class CompletionPlan:
    proposal_ids:tuple[str,...]
    witness:tuple[HypotheticalStep,...]
    requires_fit_revalidation:bool
    epistemic_status:str='conditional_under_explicit_hypothetical_overlay_only'
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class HypotheticalCompletion:
    status:str
    reason:str
    pin:CatalogPin
    query:Query
    target:str
    proposals:tuple[Proposal,...]
    plans:tuple[CompletionPlan,...]
    rejected_conflict_masks:tuple[tuple[str,...],...]
    work:int
    current_work:int
    index_work:int
    search_work:int
    completeness_work:int
    qualification_work:int
    subset_checks:int
    complete:bool
    method:str
    finite_declared_universe_only:bool=True
    possible_worlds_complete:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if n>self.cap-self.work:raise _Stop('hypothetical_work_limit')
        self.work+=n

def _name(x):return type(x) is str and 0<len(x)<=256 and bool(x.strip()) and '\x00' not in x

def _validate(binding,w,pin,q,target,proposals,b,m):
    m.charge()
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(w) is not binding.map_type or type(pin) is not CatalogPin:raise _Refuse('actual_current_HKB_required')
    if type(q) is not Query or q.object is not None or not _name(target):raise _Refuse('explicit_known_typed_target_required')
    role_type,_=_actual_local_types(w);r=_canonical_local_role(w,q.predicate,role_type)
    if r is None or w.entities.get(target)!=r.target:raise _Refuse('explicit_known_typed_target_required')
    if type(proposals) is not tuple or len(proposals)>b.max_proposals:raise _Stop('proposal_limit')
    seen=set()
    for p in proposals:
        m.charge()
        if type(p) is not Proposal or not all(_name(x) for x in (p.id,p.subject,p.predicate,p.object)) or p.id in seen:
            raise _Refuse('invalid_or_duplicate_proposal_id')
        seen.add(p.id);r=_canonical_local_role(w,p.predicate,role_type)
        if r is None or w.entities.get(p.subject)!=r.domain or w.entities.get(p.object)!=r.target:raise _Refuse('ill_typed_proposal')
        if (p.subject,p.predicate,p.object)==(q.subject,q.predicate,target):raise _Refuse('direct_target_self_observation_unqualified')

class _Slots:
    """Bounded same-call **actual** observation lookup plus separate proposal labels."""
    def __init__(self,w,pin,proposals,b,m):
        self.w,self.pin,self.p,self.b,self.m=w,pin,proposals,b,m
        self.role_type,self.fact_type=_actual_local_types(w)
        self.groups={};self.rows=0;self.proposed=defaultdict(list);self.functional_masks={}
        for i,p in enumerate(proposals):
            m.charge();key=p.subject,p.predicate;self.proposed[key].append((i,p))
            if self.role(p.predicate).functional:
                m.charge();self.functional_masks[key]=self.functional_masks.get(key,0)|(1<<i)
    def role(self,p):
        role=_canonical_local_role(self.w,p,self.role_type)
        if role is None:raise _Refuse('unknown_current_role')
        return role
    def actual(self,a,p):
        self.m.charge();key=a,p
        if key in self.groups:return self.groups[key]
        if len(self.groups)>=self.b.max_slots:raise _Stop('overlay_slot_limit')
        role=self.role(p)
        if self.w.entities.get(a)!=role.domain:raise _Refuse('ill_typed_overlay_slot')
        self.m.charge();raw=self.w.lookup(self.pin.context,a,p)
        if type(raw) is not tuple:raise _Refuse('invalid_actual_slot')
        if len(raw)>self.b.max_rows-self.rows:raise _Stop('overlay_row_limit')
        self.m.charge(len(raw));self.rows+=len(raw);groups={};last=None
        for f in raw:
            _require_local_fact(f,self.fact_type)
            e=_edge(self.w,f,a,p,self.pin.context,self.pin.scope_version,role)
            if last is not None and e.id<=last:raise _Refuse('noncanonical_actual_slot')
            last=e.id;groups.setdefault(e.object,[]).append(Receipt(e.id,e.source,e.version,e.scope_version))
        self.m.charge(len(groups));g={v:tuple(rs) for v,rs in groups.items()};self.groups[key]=g;return g
    def positive(self,a,p):
        g=self.actual(a,p);out={v:[0] for v in g};self.m.charge(len(g))
        for i,x in self.proposed.get((a,p),()):
            self.m.charge()
            if x.object not in g:out.setdefault(x.object,[]).append(1<<i)
        return out
    def selected(self,a,p,mask,witness=False,strict=True):
        g=self.actual(a,p);self.m.charge(len(g))
        out={v:HypotheticalHop(a,p,v,rs) if witness else None for v,rs in g.items()}
        for i,x in self.proposed.get((a,p),()):
            self.m.charge()
            if mask>>i&1 and x.object not in out:
                out[x.object]=HypotheticalHop(a,p,x.object,(),x.id) if witness else None
        if strict and self.role(p).functional and len(out)>1:raise _Conflict
        return out
    def proposal_conflicts(self,mask):
        # Added observations themselves cannot introduce an ambiguous
        # functional slot, even if not reached by this query's current path.
        for key,bits in self.functional_masks.items():
            self.m.charge()
            if mask&bits:self.selected(*key,mask)
    def ids(self,mask):
        self.m.charge(len(self.p));return tuple(p.id for i,p in enumerate(self.p) if mask>>i&1)

class _Conflict(Exception):pass

def _by(productions,m):
    by=defaultdict(list)
    for p in productions:m.charge();by[p.head].append(p)
    return by

def _insert(bucket,mask,m,b):
    # Inclusion dominance is valid for future union of positive supports.
    for x in bucket:
        m.charge()
        if x&mask==x:return False
    remove=[]
    for x in bucket:
        m.charge()
        if mask&x==mask:remove.append(x)
    for x in remove:m.charge();bucket.remove(x)
    if len(bucket)>=b.max_masks_per_bucket:raise _Stop('proposal_antichain_limit')
    m.charge();bucket.add(mask);return True

def _put(table,key,mask,m,b,cap):
    m.charge()
    if key not in table and len(table)>=cap:raise _Stop('overlay_frontier_limit')
    return _insert(table.setdefault(key,set()),mask,m,b)

def _paths(s,subject,p,initial,m,b):
    front={subject:set(initial)}
    if p.guard:
        gp,gv=p.guard;options=s.positive(subject,gp).get(gv,())
        f={}
        for mask in initial:
            for g in options:_put(f,subject,mask|g,m,b,b.max_prefix_entries)
        front=f
    for role in p.prefix:
        nxt={};entries=0
        for u,ms in front.items():
            options=s.positive(u,role)
            for v,vs in options.items():
                for x in ms:
                    for y in vs:
                        if _put(nxt,v,x|y,m,b,b.max_prefix_entries):entries+=1
                        if entries>b.max_prefix_entries:raise _Stop('overlay_prefix_mask_limit')
        front=nxt
        if not front:break
    return front

def _forward(s,productions,root,target,b,m):
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('forward_root_limit')
    by=_by(productions,m);table={root:{0}};todo=deque([(root,0)]);out=set();states=1
    while todo:
        x,mask=todo.popleft();m.charge()
        if mask not in table[x]:continue
        for v in s.positive(x.subject,x.predicate).get(target,()):
            _insert(out,mask|v,m,b)
        for p in by[x.predicate]:
            m.charge()
            front=_paths(s,x.subject,p,(mask,),m,b)
            if p.tail is None:
                for v in front.get(target,()):_insert(out,v,m,b)
            else:
                for v,ms in front.items():
                    dest=ProductState(v,p.tail)
                    for n in ms:
                        if _put(table,dest,n,m,b,b.max_product_states):
                            states+=1
                            if states>b.max_symbolic_states:raise _Stop('forward_symbolic_state_limit')
                            todo.append((dest,n))
    return frozenset(out)

def _reverse_independent(s,productions,root,target,b,m):
    """Independent root-reachable potential graph + backward support LFP."""
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('reverse_root_limit')
    by=_by(productions,m);todo=deque([root]);seen={root};parents=defaultdict(dict);accept=defaultdict(set);entries=0
    while todo:
        x=todo.popleft();m.charge()
        for v in s.positive(x.subject,x.predicate).get(target,()):_insert(accept[x],v,m,b)
        for p in by[x.predicate]:
            m.charge()
            # Independent path support propagation starts at zero and stores
            # complete transition support alternatives, not parent masks.
            front={x.subject:{0}}
            if p.guard:
                gp,gv=p.guard;gs=s.positive(x.subject,gp).get(gv,());front={x.subject:set(gs)} if gs else {}
            for role in p.prefix:
                nxt={};count=0
                for u,ms in front.items():
                    for v,vs in s.positive(u,role).items():
                        for a in ms:
                            for d in vs:
                                if _put(nxt,v,a|d,m,b,b.max_prefix_entries):count+=1
                                if count>b.max_prefix_entries:raise _Stop('reverse_prefix_mask_limit')
                front=nxt
                if not front:break
            if p.tail is None:
                for z in front.get(target,()):_insert(accept[x],z,m,b)
            else:
                for v,ms in front.items():
                    y=ProductState(v,p.tail);m.charge()
                    if y not in seen:
                        if len(seen)>=b.max_product_states:raise _Stop('reverse_product_limit')
                        seen.add(y);todo.append(y)
                    for z in ms:
                        if _insert(parents[y].setdefault(x,set()),z,m,b):
                            entries+=1
                            if entries>b.max_symbolic_states:raise _Stop('reverse_transition_limit')
    table=defaultdict(set);agenda=deque();states=0
    for x,ms in accept.items():
        for z in ms:
            if _insert(table[x],z,m,b):
                states+=1
                if states>b.max_symbolic_states:raise _Stop('reverse_ranked_state_limit')
                agenda.append((x,z))
    while agenda:
        y,mask=agenda.popleft();m.charge()
        if mask not in table[y]:continue
        for x,edges in parents[y].items():
            for e in edges:
                if _insert(table[x],mask|e,m,b):
                    states+=1
                    if states>b.max_symbolic_states:raise _Stop('reverse_ranked_state_limit')
                    agenda.append((x,mask|e))
    return frozenset(table[root])

@dataclass(frozen=True)
class _Overlay:
    conflict:bool
    values:frozenset
    states:frozenset
    witness:tuple[HypotheticalStep,...]=()

def _overlay_witness(s,productions,root,target,mask,b,m):
    if b.max_product_states<1:raise _Stop('witness_root_limit')
    by=_by(productions,m);parents={root:(None,None,(),None,0)};todo=deque([root]);values=set();chosen=None
    try:
        s.proposal_conflicts(mask)
        while todo:
            x=todo.popleft();m.charge();rank=parents[x][4]
            ob=s.selected(x.subject,x.predicate,mask,True)
            for v,h in ob.items():
                m.charge();values.add(v)
                if v==target and chosen is None:chosen=HypotheticalStep(x,None,None,(),None,h)
            for p in by[x.predicate]:
                m.charge();guard=None
                if p.guard:
                    gp,gv=p.guard;g=s.selected(x.subject,gp,mask,True)
                    if gv not in g:continue
                    guard=g[gv]
                front={x.subject:()}
                for role in p.prefix:
                    nxt={}
                    for u,prior in front.items():
                        for v,h in s.selected(u,role,mask,True).items():
                            m.charge()
                            if v not in nxt:
                                if len(nxt)>=b.max_prefix_entries:raise _Stop('witness_prefix_limit')
                                m.charge(len(prior)+1);nxt[v]=prior+(h,)
                    front=nxt
                    if not front:break
                for v,hs in front.items():
                    m.charge()
                    if p.tail is None:
                        values.add(v)
                        if v==target and chosen is None:chosen=HypotheticalStep(x,p.key,guard,hs,None)
                    else:
                        y=ProductState(v,p.tail)
                        if y not in parents:
                            if len(parents)>=b.max_product_states or rank+1>b.max_rank:raise _Stop('overlay_rank_or_product_limit')
                            parents[y]=(x,p.key,hs,guard,rank+1);todo.append(y)
        witness=[]
        if chosen is not None:
            witness=[chosen];y=chosen.state
            while y!=root:
                m.charge();x,k,hs,g,_=parents[y];witness.append(HypotheticalStep(x,k,g,hs,y));y=x
            witness.reverse()
        m.charge(len(values)+len(parents)+len(witness))
        return _Overlay(False,frozenset(values),frozenset(parents),tuple(witness))
    except _Conflict:return _Overlay(True,frozenset(),frozenset())

def _literal(s,productions,root,mask,b,m,relaxed=False):
    """Independent complete set-only actual+proposal overlay closure."""
    if b.max_product_states<1:raise _Stop('literal_root_limit')
    by=_by(productions,m);pending=[root];seen={root};values=set()
    try:
        if not relaxed:s.proposal_conflicts(mask)
        while pending:
            x=pending.pop();m.charge();actual=s.selected(x.subject,x.predicate,mask,strict=not relaxed);m.charge(len(actual));values.update(actual)
            for p in by[x.predicate]:
                m.charge()
                if p.guard:
                    gp,gv=p.guard
                    if gv not in s.selected(x.subject,gp,mask,strict=not relaxed):continue
                # Ordered-set frontier: actual rows are checked in ascending
                # IDs; explicit proposals and productions fix insertion order.
                # Preserve independent DFS and existing per-value update fee.
                front={x.subject:None}
                for role in p.prefix:
                    nxt={}
                    for u in front:
                        vs=s.selected(u,role,mask,strict=not relaxed);m.charge(len(vs));nxt.update(vs)
                        if len(nxt)>b.max_prefix_entries:raise _Stop('literal_prefix_limit')
                    front=nxt
                    if not front:break
                m.charge(len(front))
                if p.tail is None:values.update(front)
                else:
                    for v in front:
                        y=ProductState(v,p.tail)
                        if y not in seen:
                            if len(seen)>=b.max_product_states:raise _Stop('literal_product_limit')
                            seen.add(y);pending.append(y)
        m.charge(len(values)+len(seen));return _Overlay(False,frozenset(values),frozenset(seen))
    except _Conflict:return _Overlay(True,frozenset(),frozenset())

def _verify_witness(s,productions,root,target,mask,witness,m,b):
    by={p.key:p for p in productions};m.charge(len(by))
    allowed={p.id:p for i,p in enumerate(s.p) if mask>>i&1};m.charge(len(s.p))
    if type(witness) is not tuple or not witness or len(witness)>b.max_rank+1:raise _Refuse('invalid_hypothetical_witness')
    used=set()
    def hop(h,a,p,v=None):
        m.charge()
        if type(h) is not HypotheticalHop or h.subject!=a or h.predicate!=p or v is not None and h.object!=v:raise _Refuse('hypothetical_hop_type')
        if h.proposal_id is None:
            if s.actual(a,p).get(h.object)!=h.actual_receipts or not h.actual_receipts:raise _Refuse('actual_hop_receipt_mismatch')
            m.charge(len(h.actual_receipts))
        else:
            z=allowed.get(h.proposal_id)
            if z is None or (z.subject,z.predicate,z.object)!=(a,p,h.object) or h.actual_receipts!=():raise _Refuse('proposal_hop_mismatch')
            used.add(z.id)
        return h.object
    expect=root;seen=set()
    for i,step in enumerate(witness):
        m.charge()
        if type(step) is not HypotheticalStep or step.state!=expect or expect in seen:raise _Refuse('hypothetical_product_rank')
        seen.add(expect);last=i==len(witness)-1
        if step.law is None:
            if not last or step.tail is not None or step.hops or step.guard is not None or step.observed_seed is None:raise _Refuse('hypothetical_seed_shape')
            hop(step.observed_seed,expect.subject,expect.predicate,target);continue
        p=by.get(step.law)
        if p is None or p.head!=expect.predicate or step.observed_seed is not None:raise _Refuse('hypothetical_rule_mismatch')
        if p.guard:
            hop(step.guard,expect.subject,p.guard[0],p.guard[1])
        elif step.guard is not None:raise _Refuse('unexpected_hypothetical_guard')
        a=expect.subject
        if type(step.hops) is not tuple or len(step.hops)!=len(p.prefix):raise _Refuse('hypothetical_path_length')
        for role,h in zip(p.prefix,step.hops):a=hop(h,a,role)
        if p.tail is None:
            if not last or step.tail is not None or a!=target:raise _Refuse('hypothetical_terminal_mismatch')
        else:
            if last or step.tail!=ProductState(a,p.tail):raise _Refuse('hypothetical_tail_mismatch')
            expect=step.tail
    if used!=set(allowed):raise _Refuse('nonminimal_or_unused_proposal')

def minimal_hypothetical_completion(binding,world,pin,query,laws,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method='symbolic'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(declared_universe) is not bool or type(method) is not str or method not in ('symbolic','exhaustive','branch'):raise ValueError('bounded explicit hypothetical operation required')
    pre=_Meter(total_work_units);base=idx=sw=iw=qw=checks=0;m=None
    def finish(status,reason,plans=(),rejected=(),complete=False):
        r=HypotheticalCompletion(status,reason,pin,query,target,proposals if type(proposals) is tuple and len(proposals)<=hypothetical_budget.max_proposals else (),plans,rejected,pre.work+base+idx+sw+iw+qw,base,pre.work+idx,sw,iw,qw,checks,complete,method)
        assert r.work<=total_work_units
        return r
    if not declared_universe:return finish('refused','explicit_finite_proposal_universe_required')
    try:
        _validate(binding,world,pin,query,target,proposals,hypothetical_budget,pre)
        r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-pre.work,budget.max_work_units)),catalog_budget=catalog_budget)
        base=r.work
        if not r.complete:return finish(r.status,r.reason)
        v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-pre.work-base,budget.max_work_units)),catalog_budget=catalog_budget)
        base+=v.work
        if not v.ok:return finish('deferred',v.reason)
        m=_Meter(total_work_units-pre.work-base);phase='index';m.charge(len(r.values)+1)
        if target in {x.object for x in r.values}:
            idx=m.work;return finish('current_goal_present','actual_current_goal_already_derivable',complete=True)
        s=_Slots(world,pin,proposals,hypothetical_budget,m);ind=_Slots(world,pin,proposals,hypothetical_budget,m)
        root=ProductState(query.subject,query.predicate);keys={p.key for p in r.productions};m.charge(len(keys)+len(laws))
        fit=any(any(scope==pin.context for scope,_ in law.fit_versions) for law in laws if law.key in keys);m.charge(sum(len(l.fit_versions) for l in laws if l.key in keys))
        idx=m.work;phase='search';start=m.work
        valid=[];rejected=[];cached={}
        if method=='symbolic':
            candidates=_forward(s,r.productions,root,target,hypothetical_budget,m);sw=m.work-start
            phase='independent';start=m.work
            independent=_reverse_independent(ind,r.productions,root,target,hypothetical_budget,m);iw=m.work-start
            if candidates!=independent:raise _Refuse('positive_mask_family_mismatch')
            phase='qualification';start=m.work
            m.charge(len(candidates)*(1+len(candidates).bit_length()))
            for mask in sorted(candidates):
                if not mask:raise _Refuse('zero_completion_contradicts_current_absence')
                checks+=1
                literal=_literal(ind,r.productions,root,mask,hypothetical_budget,m)
                producer=_overlay_witness(s,r.productions,root,target,mask,hypothetical_budget,m)
                if (literal.conflict,literal.values,literal.states)!=(producer.conflict,producer.values,producer.states):raise _Refuse('strict_overlay_mismatch')
                if literal.conflict:rejected.append(mask);continue
                if target not in literal.values:raise _Refuse('positive_mask_target_missing')
                valid.append(mask);cached[mask]=producer.witness
            qw=m.work-start
        elif method=='branch':
            # Bounded exact implicit branch-and-bound: prune a subtree only
            # on known valid/conflicting subset or positive relaxed upper
            # closure without target. Upper evaluator ignores conflicts
            # explicitly, so a conflicting all-remaining overlay never
            # incorrectly excludes a smaller consistent completion.
            n=len(proposals);valid_set=set();conflict_set=set();allbits=(1<<n)-1
            def known(mask):
                for k in valid_set:
                    m.charge()
                    if k&mask==k:return True
                for k in conflict_set:
                    m.charge()
                    if k&mask==k:return True
                return False
            def visit(mask,first):
                nonlocal checks
                m.charge()
                if known(mask):return
                if mask:
                    checks+=1
                    literal=_literal(ind,r.productions,root,mask,hypothetical_budget,m)
                    if literal.conflict:
                        _insert(conflict_set,mask,m,hypothetical_budget);return
                    if target in literal.values:
                        if _insert(valid_set,mask,m,hypothetical_budget):
                            # Drop dominated candidate certificates, retain
                            # only the current valid antichain.
                            m.charge(len(cached))
                            for k in tuple(cached):
                                if k not in valid_set:del cached[k]
                            cached[mask]=literal
                        return
                if first>=n:return
                upper=mask|(allbits&~((1<<first)-1));checks+=1
                possible=_literal(ind,r.productions,root,upper,hypothetical_budget,m,relaxed=True)
                if target not in possible.values:return
                for i in range(first,n):
                    m.charge();visit(mask|(1<<i),i+1)
            visit(0,0);valid=list(valid_set);rejected=list(conflict_set)
            sw=m.work-start;phase='qualification';start=m.work
            for mask in valid:
                literal=cached[mask];producer=_overlay_witness(s,r.productions,root,target,mask,hypothetical_budget,m)
                if (literal.conflict,literal.values,literal.states)!=(producer.conflict,producer.values,producer.states):raise _Refuse('strict_overlay_mismatch')
                cached[mask]=producer.witness
            qw=m.work-start
        else:
            # Strong static enumeration by cardinality, prune supersets of
            # known valid or conflicting masks. Exact actual raw slots reused
            # only within this current call. No hidden exponential work.
            n=len(proposals);prune=[]
            for size in range(1,n+1):
                m.charge()
                for inds in combinations(range(n),size):
                    m.charge(1+len(inds));mask=0
                    for i in inds:mask|=1<<i
                    skip=False
                    for k in prune:
                        m.charge()
                        if k&mask==k:skip=True;break
                    if skip:continue
                    checks+=1
                    literal=_literal(ind,r.productions,root,mask,hypothetical_budget,m)
                    if literal.conflict:prune.append(mask);rejected.append(mask)
                    elif target in literal.values:
                        prune.append(mask);valid.append(mask);cached[mask]=literal
                    if len(prune)>hypothetical_budget.max_symbolic_states:raise _Stop('exhaustive_prune_limit')
            sw=m.work-start;phase='qualification';start=m.work
            for mask in valid:
                literal=cached[mask];producer=_overlay_witness(s,r.productions,root,target,mask,hypothetical_budget,m)
                if (literal.conflict,literal.values,literal.states)!=(producer.conflict,producer.values,producer.states):raise _Refuse('strict_overlay_mismatch')
                cached[mask]=producer.witness
            qw=m.work-start
        phase='final';start=m.work
        if len(valid)>hypothetical_budget.max_plans:raise _Stop('completion_plan_limit')
        plans=[]
        m.charge(len(valid)*(1+len(valid).bit_length()))
        for mask in sorted(valid):
            witness=cached[mask];_verify_witness(ind,r.productions,root,target,mask,witness,m,hypothetical_budget)
            plans.append(CompletionPlan(s.ids(mask),witness,fit))
        if len(rejected)>hypothetical_budget.max_plans:raise _Stop('conflict_mask_limit')
        m.charge(len(rejected)*(1+len(rejected).bit_length()));bad=tuple(s.ids(mask) for mask in sorted(set(rejected)))
        qw+=m.work-start
        return finish('minimal_hypothetical_completions' if plans else 'no_completion_in_declared_finite_universe','positive_minimal_masks_strict_current_overlay_verified',tuple(plans),bad,True)
    except _Stop as ex:
        if m is not None:
            if phase=='index':idx=m.work
            elif phase=='search':sw=m.work-start
            elif phase=='independent':iw=m.work-start
            elif phase=='qualification':qw=m.work-start
            elif phase=='final':qw+=m.work-start
        return finish('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        if m is not None:
            if phase=='index':idx=m.work
            elif phase=='search':sw=m.work-start
            elif phase=='independent':iw=m.work-start
            elif phase=='qualification':qw=m.work-start
            elif phase=='final':qw+=m.work-start
        return finish('refused',str(ex))

@dataclass(frozen=True)
class CompletionVerification:
    ok:bool
    reason:str
    work:int

def verify_hypothetical_completion(binding,world,pin,query,laws,result,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method=None):
    """Fresh complete result replay; alternate exact method may verify plans.

    Rejected conflict masks are examined diagnostic subsets, not a complete
    conflict-family certificate; cross-method verification compares only the
    exact minimal plans and current goal status.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or method is not None and (type(method) is not str or method not in ('symbolic','exhaustive','branch')):raise ValueError('bounded hypothetical verification')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not HypotheticalCompletion or result.complete is not True or result.pin!=pin or result.query!=query or result.target!=target or type(result.proposals) is not tuple or result.proposals!=proposals or type(result.method) is not str or type(result.status) is not str or type(result.reason) is not str or result.method not in ('symbolic','exhaustive','branch') or result.finite_declared_universe_only is not True or result.possible_worlds_complete is not False or result.execution_permitted is not False or result.write_permitted is not False or result.hkb_support_qualified is not False:
            raise _Refuse('invalid_completion_result')
        if type(result.plans) is not tuple or len(result.plans)>hypothetical_budget.max_plans:raise _Refuse('invalid_completion_family')
        for p in result.plans:
            m.charge()
            if type(p) is not CompletionPlan or type(p.proposal_ids) is not tuple or not all(type(x) is str for x in p.proposal_ids) or type(p.witness) is not tuple or p.execution_permitted is not False or p.write_permitted is not False or p.hkb_support_qualified is not False or type(p.requires_fit_revalidation) is not bool or p.epistemic_status!='conditional_under_explicit_hypothetical_overlay_only':
                raise _Refuse('invalid_completion_plan')
            def checked_hop(h):
                if h is None:return
                m.charge()
                if type(h) is not HypotheticalHop or not all(type(x) is str for x in (h.subject,h.predicate,h.object)) or type(h.actual_receipts) is not tuple or h.proposal_id is not None and type(h.proposal_id) is not str:
                    raise _Refuse('invalid_completion_hop')
                m.charge(len(h.actual_receipts))
                if not all(type(x) is Receipt and all(type(v) is str for v in (x.id,x.source,x.version,x.scope_version)) for x in h.actual_receipts):
                    raise _Refuse('invalid_completion_source')
            for st in p.witness:
                m.charge()
                if type(st) is not HypotheticalStep or type(st.state) is not ProductState or not all(type(x) is str for x in (st.state.subject,st.state.predicate)) or st.law is not None and type(st.law) is not str or st.tail is not None and type(st.tail) is not ProductState or type(st.hops) is not tuple or len(st.hops)>4:
                    raise _Refuse('invalid_completion_step')
                checked_hop(st.guard);checked_hop(st.observed_seed)
                for h in st.hops:checked_hop(h)
        replay=minimal_hypothetical_completion(binding,world,pin,query,laws,target=target,proposals=proposals,total_work_units=total_work_units-m.work,declared_universe=declared_universe,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method=result.method if method is None else method)
        if not replay.complete:return CompletionVerification(False,replay.reason,m.work+replay.work)
        # Exact same deterministic ordered witness and source/overlay lane
        # replay, plus independent complete candidate family in replay.
        ok=(result.status,result.reason,result.plans)==(replay.status,replay.reason,replay.plans)
        if replay.method==result.method:ok=ok and result.rejected_conflict_masks==replay.rejected_conflict_masks
        return CompletionVerification(ok,'independent_complete_hypothetical_replay' if ok else 'completion_replay_mismatch',m.work+replay.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return CompletionVerification(False,str(ex),m.work)
