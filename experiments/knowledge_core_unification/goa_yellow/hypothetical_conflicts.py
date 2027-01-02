"""Exact finite, addition-only right-regular proposal incompatibility family.

Unlike the earlier completion operator's *examined* conflicting supports,
this diagnostic enumerates all inclusion-minimal conflicting subsets in the
explicit caller finite universe, independently of target success. Conflicts
are (i) selected proposals touching a functional slot with competing values,
or (ii) a current actual/proposed conflicting observed guard at a reached
typed product state. No global database consistency, target falsity or
possible-world unsatisfiability claim. No fact/source creation or writes.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from itertools import combinations
from .regular_hypothetical import (Proposal,HypotheticalBudget,HypotheticalHop,HypotheticalStep,
    _Meter,_Slots,_validate,_literal,_by,_paths,_put,_insert)
from .regular_recursive import (_Regular,_Ineligible,regular_recursive,verify_regular,ProductState)
from .recursive_reasoning import _Stop,_Refuse,RecursiveBudget
from .law_catalog import CatalogBudget,CatalogPin
from .proofs import Query,Receipt,MAX_WORK

@dataclass(frozen=True)
class ConflictValue:
    object:str
    actual_receipts:tuple[Receipt,...]
    selected_proposal_ids:tuple[str,...]

@dataclass(frozen=True)
class ConflictWitness:
    kind:str # proposal_touched_functional_slot | reachable_functional_guard
    subject:str
    predicate:str
    state:ProductState|None
    law:str|None
    path:tuple[HypotheticalStep,...] # ordered grounded root-to-conflict
    values:tuple[ConflictValue,...]
    triggering_proposal_ids:tuple[str,...]

@dataclass(frozen=True)
class IncompatibleSubset:
    proposal_ids:tuple[str,...]
    witness:ConflictWitness
    epistemic_status:str='incompatible_in_declared_current_overlay_only'
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class HypotheticalConflicts:
    status:str
    reason:str
    pin:CatalogPin
    query:Query
    target:str
    proposals:tuple[Proposal,...]
    current_goal_status:str
    incompatible:tuple[IncompatibleSubset,...]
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
    global_unsat_claim:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

def _pairs(options,m,b):
    # distinct logical values only; actual mask0 dominates identical
    # proposed value when deriving guard reachability/conflict.
    vs=tuple(options);m.charge(len(vs));out=set()
    for i,a in enumerate(vs):
        for other in vs[i+1:]:
            m.charge()
            for u in options[a]:
                for v in options[other]:_insert(out,u|v,m,b)
    return out

def _touched(s,m,b):
    family=set()
    for k,bits in s.functional_masks.items():
        m.charge()
        for z in _pairs(s.positive(*k),m,b):
            if z:_insert(family,z,m,b)
            else:
                # Actual slot already ambiguous, not necessarily reachable.
                # Any selected proposal touching it invokes conflict check.
                for i,_ in s.proposed[k]:_insert(family,1<<i,m,b)
    return family

def _covered(family,mask,m):
    for x in family:
        m.charge()
        if x&mask==x:return True
    return False

def _forward_conflicts(s,productions,root,b,m):
    family=_touched(s,m,b);by=_by(productions,m)
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('conflict_forward_root_limit')
    table={root:{0}};todo=deque([(root,0)]);insertions=1
    while todo:
        x,mask=todo.popleft();m.charge()
        if mask not in table[x] or _covered(family,mask,m):continue
        guards=set()
        for p in by[x.predicate]:
            m.charge()
            if p.guard and p.guard[0] not in guards:
                gp,_=p.guard;guards.add(gp)
                for z in _pairs(s.positive(x.subject,gp),m,b):_insert(family,mask|z,m,b)
        if _covered(family,mask,m):continue
        for p in by[x.predicate]:
            m.charge()
            if p.tail is None:continue # extensional terminal paths all set-valued
            for u,ms in _paths(s,x.subject,p,(mask,),m,b).items():
                y=ProductState(u,p.tail)
                for z in ms:
                    if _covered(family,z,m):continue
                    if _put(table,y,z,m,b,b.max_product_states):
                        insertions+=1
                        if insertions>b.max_symbolic_states:raise _Stop('conflict_forward_state_limit')
                        todo.append((y,z))
    return frozenset(family)

def _literal_pairs(s,a,p,m,b,touched=False):
    # Independent literal raw value alternatives, including redundant
    # same-value proposal IDs. Pair distinct values; antichain only later.
    actual=s.actual(a,p);alternatives=[(v,0) for v in actual]
    m.charge(len(alternatives))
    for i,q in s.proposed.get((a,p),()):
        m.charge();alternatives.append((q.object,1<<i))
    out=set()
    for i,(v,x) in enumerate(alternatives):
        for w,y in alternatives[i+1:]:
            m.charge()
            if v==w:continue
            z=x|y
            if touched and not z:
                for j,_ in s.proposed.get((a,p),()):_insert(out,1<<j,m,b)
            else:_insert(out,z,m,b)
    return out

def _reverse_conflicts(s,productions,root,b,m,actual_only=False,touched=None):
    # Independent potential root-reachable product graph and backward
    # conflict support LFP. No forward pruning or producer memo used.
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('conflict_reverse_root_limit')
    by=_by(productions,m);todo=deque([root]);seen={root};parents=defaultdict(dict);accept=defaultdict(set);entries=0
    while todo:
        x=todo.popleft();m.charge()
        for p in by[x.predicate]:
            m.charge()
            if p.guard:
                gp,_=p.guard
                if actual_only:
                    if len(s.actual(x.subject,gp))>1:_insert(accept[x],0,m,b)
                else:
                    for z in _literal_pairs(s,x.subject,gp,m,b):_insert(accept[x],z,m,b)
            if p.tail is None:continue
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
                                if count>b.max_prefix_entries:raise _Stop('conflict_reverse_prefix_limit')
                front=nxt
                if not front:break
            for v,ms in front.items():
                y=ProductState(v,p.tail);m.charge()
                if y not in seen:
                    if len(seen)>=b.max_product_states:raise _Stop('conflict_reverse_product_limit')
                    seen.add(y);todo.append(y)
                for z in ms:
                    if _insert(parents[y].setdefault(x,set()),z,m,b):
                        entries+=1
                        if entries>b.max_symbolic_states:raise _Stop('conflict_reverse_transition_limit')
    table=defaultdict(set);agenda=deque();states=0
    for x,ms in accept.items():
        for z in ms:
            if _insert(table[x],z,m,b):
                states+=1
                if states>b.max_symbolic_states:raise _Stop('conflict_reverse_state_limit')
                agenda.append((x,z))
    while agenda:
        y,mask=agenda.popleft();m.charge()
        if mask not in table[y]:continue
        for x,edges in parents[y].items():
            for e in edges:
                if _insert(table[x],mask|e,m,b):
                    states+=1
                    if states>b.max_symbolic_states:raise _Stop('conflict_reverse_state_limit')
                    agenda.append((x,mask|e))
    if actual_only:
        return _combine_touched_actual(touched,table[root],m)
    out=set(table[root])
    for a,p in s.functional_masks:
        m.charge()
        for z in _literal_pairs(s,a,p,m,b,touched=True):_insert(out,z,m,b)
    return frozenset(out)

def _direct_touched(s,b,m,independent=False):
    """Exact touched-local pair family without pairwise antichain scans.

    A proposal has only one slot. Within an initially empty functional slot
    pair IDs from two distinct values are the minimal conflicts. With one
    actual value each differing ID is singleton; with actual ambiguity
    every touching proposal ID is singleton. Distinct slots have disjoint
    proposal IDs, so no cross-slot subsumption.
    """
    out=set();single=0;groups=[]
    for key in s.functional_masks:
        m.charge();actual=s.actual(*key);ps=s.proposed[key]
        if len(actual)>1:
            for i,_ in ps:m.charge();out.add(1<<i);single|=1<<i
        elif len(actual)==1:
            v,=actual
            for i,p in ps:
                m.charge()
                if p.object!=v:out.add(1<<i);single|=1<<i
        else:
            by=defaultdict(list)
            for i,p in ps:m.charge();by[p.object].append(1<<i)
            gb=[]
            for ids in by.values():
                bits=0
                for bit in ids:m.charge();bits|=bit
                gb.append(bits)
            groups.append(tuple(gb))
            if independent:
                # independently enumerate literal proposal pairs
                for j,(i,p) in enumerate(ps):
                    for k,q in ps[j+1:]:
                        m.charge()
                        if p.object!=q.object:out.add((1<<i)|(1<<k))
            else:
                vs=tuple(by);m.charge(len(vs))
                for j,a in enumerate(vs):
                    for z in vs[j+1:]:
                        m.charge()
                        for x in by[a]:
                            for y in by[z]:m.charge();out.add(x|y)
        if len(out)>b.max_symbolic_states:raise _Stop('direct_conflict_family_limit')
    return frozenset(out),(single,tuple(groups))

def _touched_bad(test,mask,m):
    single,groups=test;m.charge()
    if single&mask:return True
    for gs in groups:
        hit=False
        for g in gs:
            m.charge()
            if g&mask:
                if hit:return True
                hit=True
    return False

def _combine_touched_actual(touched,actual,m):
    # Minimal actual-ambiguity-reach masks dominated by any touched mask
    # are not minimal global conflict. Remaining singleton actual masks
    # can dominate a touched pair. Two-bit equality already excluded.
    singles=0;pairs=set()
    for x in touched:
        m.charge()
        if x.bit_count()==1:singles|=x
        else:pairs.add(x)
    extra=set()
    for x in actual:
        m.charge()
        if x&singles:continue
        # exact two-bit subset test by enumerating selected bit pairs;
        # only touched pairs, not all incompatible powersets.
        bits=[];z=x
        while z:
            m.charge();bit=z&-z;bits.append(bit);z^=bit
        dominated=False
        for i,a in enumerate(bits):
            for b in bits[i+1:]:
                m.charge()
                if a|b in pairs:dominated=True;break
            if dominated:break
        if not dominated:extra.add(x)
    es=0
    for x in extra:
        m.charge()
        if x.bit_count()==1:es|=x
    out=set(extra)
    for x in touched:
        m.charge()
        if not x&es:out.add(x)
    return frozenset(out)

def _potential_actual_ambiguity(s,productions,root,b,m,independent=False):
    # Relaxed ALL-proposal Boolean potential reachability. If no reached
    # guard has two ACTUAL values, all future conflict subsets are exactly
    # the explicit touched-local family. No target success assumption.
    if b.max_product_states<1:raise _Stop('potential_conflict_root_limit')
    by=_by(productions,m);todo=deque([root]);seen={root};all_mask=(1<<len(s.p))-1
    while todo:
        x=todo.pop() if independent else todo.popleft();m.charge()
        for p in by[x.predicate]:
            m.charge()
            if p.guard:
                gp,gv=p.guard
                if len(s.actual(x.subject,gp))>1:return True
                opts=s.selected(x.subject,gp,all_mask,strict=False) if independent else s.positive(x.subject,gp)
                if gv not in opts:continue
            if p.tail is None:continue
            # Ordered-set frontier preserves actual canonical row and
            # explicit proposal insertion order for early clash detection.
            # Values are ignored; charge each key insertion as before.
            front={x.subject:None}
            for role in p.prefix:
                nxt={}
                for u in front:
                    vs=s.selected(u,role,all_mask,strict=False) if independent else s.positive(u,role)
                    m.charge(len(vs))
                    for v in vs:nxt[v]=None
                    if len(nxt)>b.max_prefix_entries:raise _Stop('potential_conflict_prefix_limit')
                front=nxt
                if not front:break
            for v in front:
                m.charge();y=ProductState(v,p.tail)
                if y not in seen:
                    if len(seen)>=b.max_product_states:raise _Stop('potential_conflict_product_limit')
                    seen.add(y);todo.append(y)
    return False

def _forward_projected(s,productions,root,b,m,touched,test):
    # Only actual ambiguous guard reachability can contribute a new
    # minimal conflict beyond the complete touched-local pairs.
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('projected_conflict_root_limit')
    by=_by(productions,m);table={root:{0}};todo=deque([(root,0)]);extra=set();insertions=1
    while todo:
        x,mask=todo.popleft();m.charge()
        if mask not in table[x] or _touched_bad(test,mask,m) or _covered(extra,mask,m):continue
        bad=False
        for p in by[x.predicate]:
            m.charge()
            if p.guard and len(s.actual(x.subject,p.guard[0]))>1:bad=True;break
        if bad:
            _insert(extra,mask,m,b);continue
        for p in by[x.predicate]:
            m.charge()
            if p.tail is None:continue
            for u,ms in _paths(s,x.subject,p,(mask,),m,b).items():
                y=ProductState(u,p.tail)
                for z in ms:
                    if _touched_bad(test,z,m) or _covered(extra,z,m):continue
                    if _put(table,y,z,m,b,b.max_product_states):
                        insertions+=1
                        if insertions>b.max_symbolic_states:raise _Stop('projected_conflict_state_limit')
                        todo.append((y,z))
    return _combine_touched_actual(touched,extra,m)


def _conflict_values(s,a,p,mask,m):
    actual=s.actual(a,p);group={v:[] for v in actual};m.charge(len(group));trigger=[]
    for i,q in s.proposed.get((a,p),()):
        m.charge()
        if mask>>i&1:group.setdefault(q.object,[]).append(q.id);trigger.append(q.id)
    m.charge(len(group)*(1+len(group).bit_length()))
    return tuple(ConflictValue(v,actual.get(v,()),tuple(group[v])) for v in sorted(group)),tuple(trigger)

def _as_hop(a,p,z):
    return HypotheticalHop(a,p,z.object,z.actual_receipts,None) if z.actual_receipts else HypotheticalHop(a,p,z.object,(),z.selected_proposal_ids[0])

def _witness(s,productions,root,mask,b,m):
    # Direct actual observation/proposal slot conflicts are checked first,
    # same semantics as strict independent literal overlay.
    for (a,p),bits in s.functional_masks.items():
        m.charge()
        if mask&bits:
            values,trigger=_conflict_values(s,a,p,mask,m)
            if len(values)>1:return ConflictWitness('proposal_touched_functional_slot',a,p,None,None,(),values,trigger)
    if b.max_product_states<1:raise _Stop('conflict_witness_root_limit')
    by=_by(productions,m);parents={root:(None,None,(),None,0)};todo=deque([root])
    while todo:
        x=todo.popleft();m.charge();rank=parents[x][4]
        s.selected(x.subject,x.predicate,mask) # actual scoped head audit
        for p in by[x.predicate]:
            m.charge();guard=None
            if p.guard:
                gp,gv=p.guard;values,trigger=_conflict_values(s,x.subject,gp,mask,m)
                if len(values)>1:
                    route=[];y=x
                    while y!=root:
                        m.charge();a,k,hs,g,_=parents[y];route.append(HypotheticalStep(a,k,g,hs,y));y=a
                    route.reverse()
                    return ConflictWitness('reachable_functional_guard',x.subject,gp,x,p.key,tuple(route),values,trigger)
                if not values or values[0].object!=gv:continue
                guard=_as_hop(x.subject,gp,values[0])
            front={x.subject:()}
            for role in p.prefix:
                nxt={}
                for u,hs in front.items():
                    for v,h in s.selected(u,role,mask,True).items():
                        m.charge()
                        if v not in nxt:
                            if len(nxt)>=b.max_prefix_entries:raise _Stop('conflict_witness_prefix_limit')
                            m.charge(len(hs)+1);nxt[v]=hs+(h,)
                front=nxt
                if not front:break
            if p.tail:
                for v,hs in front.items():
                    m.charge();y=ProductState(v,p.tail)
                    if y not in parents:
                        if len(parents)>=b.max_product_states or rank+1>b.max_rank:raise _Stop('conflict_witness_rank_limit')
                        parents[y]=(x,p.key,hs,guard,rank+1);todo.append(y)
    return None

def _replay_witness(s,productions,root,mask,w,m,b):
    if type(w) is not ConflictWitness or not s.w.schema[w.predicate].functional or type(w.path) is not tuple or len(w.path)>b.max_rank:raise _Refuse('invalid_conflict_witness')
    allowed={q.id:q for i,q in enumerate(s.p) if mask>>i&1};m.charge(len(s.p));used=set()
    by={p.key:p for p in productions};m.charge(len(by))
    def hop(h,a,p,v=None):
        m.charge()
        if type(h) is not HypotheticalHop or h.subject!=a or h.predicate!=p or v is not None and h.object!=v:raise _Refuse('conflict_path_hop_mismatch')
        if h.proposal_id is None:
            if not h.actual_receipts or s.actual(a,p).get(h.object)!=h.actual_receipts:raise _Refuse('actual_conflict_path_receipt_mismatch')
            m.charge(len(h.actual_receipts))
        else:
            q=allowed.get(h.proposal_id)
            if q is None or (q.subject,q.predicate,q.object)!=(a,p,h.object) or h.actual_receipts:raise _Refuse('hypothetical_conflict_path_mismatch')
            used.add(q.id)
        return h.object
    if w.kind=='proposal_touched_functional_slot':
        if w.path or w.state is not None or w.law is not None or not w.triggering_proposal_ids:raise _Refuse('invalid_touched_conflict')
    elif w.kind=='reachable_functional_guard':
        expect=root;seen=set()
        for st in w.path:
            m.charge()
            if type(st) is not HypotheticalStep or st.state!=expect or expect in seen or st.observed_seed is not None:raise _Refuse('conflict_root_path_rank')
            seen.add(expect);p=by.get(st.law)
            if p is None or p.head!=expect.predicate or p.tail is None or type(st.hops) is not tuple or len(st.hops)!=len(p.prefix):raise _Refuse('conflict_path_rule')
            if p.guard:
                gp,gv=p.guard;values,_=_conflict_values(s,expect.subject,gp,mask,m)
                if len(values)!=1 or values[0].object!=gv:raise _Refuse('earlier_inactive_or_conflicting_guard_in_witness')
                hop(st.guard,expect.subject,gp,gv)
            elif st.guard is not None:raise _Refuse('unexpected_conflict_path_guard')
            a=expect.subject
            for role,h in zip(p.prefix,st.hops):a=hop(h,a,role)
            expect=ProductState(a,p.tail)
            if st.tail!=expect:raise _Refuse('conflict_path_tail')
        p=by.get(w.law)
        if w.state!=expect or p is None or p.head!=expect.predicate or p.guard is None or (expect.subject,p.guard[0])!=(w.subject,w.predicate):raise _Refuse('conflict_guard_endpoint')
    else:raise _Refuse('invalid_conflict_kind')
    # Independently re-read/canonicalize complete actual + selected
    # conflict value groups, not just two convenient rows.
    actual=s.actual(w.subject,w.predicate);groups={v:[] for v in actual};tr=[]
    m.charge(len(groups))
    for i,q in s.proposed.get((w.subject,w.predicate),()):
        m.charge()
        if mask>>i&1:groups.setdefault(q.object,[]).append(q.id);tr.append(q.id);used.add(q.id)
    m.charge(len(groups)*(1+len(groups).bit_length()))
    values=tuple(ConflictValue(v,actual.get(v,()),tuple(groups[v])) for v in sorted(groups))
    if len(values)<2 or values!=w.values or tuple(tr)!=w.triggering_proposal_ids:raise _Refuse('conflict_slot_closure_mismatch')
    if used!=set(allowed):raise _Refuse('unused_nonminimal_conflict_proposal')

def minimal_hypothetical_conflicts(binding,world,pin,query,laws,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method='symbolic'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(declared_universe) is not bool or type(method) is not str or method not in ('symbolic','exhaustive','branch','projected','structural_branch'):raise ValueError('bounded conflict diagnostic required')
    pre=_Meter(total_work_units);base=idx=sw=iw=qw=checks=0;m=None;current_goal='unqualified';phase='pre'
    def finish(status,reason,results=(),complete=False):
        r=HypotheticalConflicts(status,reason,pin,query,target,proposals if type(proposals) is tuple and len(proposals)<=hypothetical_budget.max_proposals else (),current_goal if complete else 'unqualified',results,pre.work+base+idx+sw+iw+qw,base,pre.work+idx,sw,iw,qw,checks,complete,method)
        assert r.work<=total_work_units
        return r
    if not declared_universe:return finish('refused','explicit_finite_proposal_universe_required')
    try:
        _validate(binding,world,pin,query,target,proposals,hypothetical_budget,pre)
        r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-pre.work,budget.max_work_units)),catalog_budget=catalog_budget)
        base=r.work;preexisting=False
        if r.complete:
            v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-pre.work-base,budget.max_work_units)),catalog_budget=catalog_budget)
            base+=v.work
            if not v.ok:return finish('deferred',v.reason)
        elif r.status=='refused' and r.reason=='observed_functional_conflict':
            # Existing strict read refused on actual current guard conflict;
            # independently re-admit complete grammar before separately
            # proving exact empty-mask current conflict.
            e=_Regular(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units-pre.work-base,budget.max_work_units)),catalog_budget)
            try:e.preflight()
            except _Stop as ex:base+=e.engine.work;return finish('deferred',str(ex))
            except (_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:
                # Internal grammar exception is not current conflict proof.
                base+=e.engine.work;return finish('refused','current_conflict_grammar:'+str(ex))
            base+=e.engine.work
            if e.productions!=r.productions:return finish('refused','current_conflict_grammar_mismatch')
            preexisting=True
        else:return finish(r.status,r.reason)
        phase='index';m=_Meter(total_work_units-pre.work-base);m.charge(1+len(r.values))
        if preexisting:current_goal='conflict_refused'
        else:
            goal=next((x for x in r.values if x.object==target),None)
            current_goal='unknown' if goal is None else 'observed' if goal.status=='observed' else 'conditional'
        s=_Slots(world,pin,proposals,hypothetical_budget,m);ind=_Slots(world,pin,proposals,hypothetical_budget,m);root=ProductState(query.subject,query.predicate)
        idx=m.work;phase='search';start=m.work
        if preexisting:family=frozenset({0})
        elif method=='symbolic':
            family=_forward_conflicts(s,r.productions,root,hypothetical_budget,m);sw=m.work-start
            phase='independent';start=m.work
            reverse=_reverse_conflicts(ind,r.productions,root,hypothetical_budget,m);iw=m.work-start
            if family!=reverse:raise _Refuse('conflict_antichain_mismatch')
        elif method in ('projected','structural_branch'):
            touched,test=_direct_touched(s,hypothetical_budget,m)
            possible=_potential_actual_ambiguity(s,r.productions,root,hypothetical_budget,m)
            sw=m.work-start;phase='independent';start=m.work
            t2,_=_direct_touched(ind,hypothetical_budget,m,independent=True)
            p2=_potential_actual_ambiguity(ind,r.productions,root,hypothetical_budget,m,independent=True)
            if touched!=t2 or possible!=p2:raise _Refuse('direct_conflict_admission_mismatch')
            iw=m.work-start
            if not possible:family=touched
            elif method=='projected':
                phase='search_extra';start=m.work
                family=_forward_projected(s,r.productions,root,hypothetical_budget,m,touched,test);sw+=m.work-start
                phase='independent_extra';start=m.work
                exact=_reverse_conflicts(ind,r.productions,root,hypothetical_budget,m,actual_only=True,touched=t2);iw+=m.work-start;phase='post_extra'
                if family!=exact:raise _Refuse('projected_conflict_antichain_mismatch')
            else:
                # Stronger branch uses independently qualified direct local
                # family to prune known incompatible subsets from start.
                phase='search_extra';start=m.work
                family=set(touched);n=len(proposals);full=(1<<n)-1
                def visit2(mask,first):
                    nonlocal checks
                    m.charge()
                    if _covered(family,mask,m):return
                    if mask:
                        checks+=1
                        if _literal(ind,r.productions,root,mask,hypothetical_budget,m).conflict:_insert(family,mask,m,hypothetical_budget);return
                    if first>=n:return
                    upper=mask|(full&~((1<<first)-1));checks+=1
                    if not _literal(ind,r.productions,root,upper,hypothetical_budget,m).conflict:return
                    for i in range(first,n):m.charge();visit2(mask|(1<<i),i+1)
                visit2(0,0);sw+=m.work-start;phase='post_extra'
        elif method=='exhaustive':
            family=set()
            for size in range(1,len(proposals)+1):
                m.charge()
                for inds in combinations(range(len(proposals)),size):
                    m.charge(1+len(inds));mask=0
                    for i in inds:mask|=1<<i
                    if _covered(family,mask,m):continue
                    checks+=1
                    if _literal(ind,r.productions,root,mask,hypothetical_budget,m).conflict:_insert(family,mask,m,hypothetical_budget)
            sw=m.work-start
        else:
            family=set();n=len(proposals);full=(1<<n)-1
            def visit(mask,first):
                nonlocal checks
                m.charge()
                if _covered(family,mask,m):return
                if mask:
                    checks+=1
                    if _literal(ind,r.productions,root,mask,hypothetical_budget,m).conflict:_insert(family,mask,m,hypothetical_budget);return
                if first>=n:return
                upper=mask|(full&~((1<<first)-1));checks+=1
                # Under proved addition-only invalidity, strict compatible
                # upper overlay certifies every subset is compatible.
                if not _literal(ind,r.productions,root,upper,hypothetical_budget,m).conflict:return
                for i in range(first,n):m.charge();visit(mask|(1<<i),i+1)
            visit(0,0);sw=m.work-start
        if not preexisting and 0 in family:raise _Refuse('empty_mask_conflict_contradicts_current_closure')
        phase='qualification';start=m.work
        if len(family)>hypothetical_budget.max_plans:raise _Stop('incompatible_family_limit')
        out=[];m.charge(len(family)*(1+len(family).bit_length()))
        for mask in sorted(family):
            checks+=1
            v=_literal(ind,r.productions,root,mask,hypothetical_budget,m)
            w=_witness(s,r.productions,root,mask,hypothetical_budget,m)
            if not v.conflict or w is None:raise _Refuse('strict_conflict_not_reproduced')
            _replay_witness(ind,r.productions,root,mask,w,m,hypothetical_budget)
            out.append(IncompatibleSubset(s.ids(mask),w))
        qw=m.work-start
        return finish('preexisting_current_conflict' if preexisting else 'minimal_incompatible_proposal_subsets' if out else 'no_incompatible_subset_in_declared_universe','exact_scoped_overlay_conflict_family',tuple(out),True)
    except _Stop as ex:
        if m is not None:
            if phase=='index':idx=m.work
            elif phase=='search':sw=m.work-start
            elif phase=='independent':iw=m.work-start
            elif phase=='search_extra':sw+=m.work-start
            elif phase=='independent_extra':iw+=m.work-start
            elif phase=='qualification':qw=m.work-start
        return finish('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        if m is not None:
            if phase=='index':idx=m.work
            elif phase=='search':sw=m.work-start
            elif phase=='independent':iw=m.work-start
            elif phase=='search_extra':sw+=m.work-start
            elif phase=='independent_extra':iw+=m.work-start
            elif phase=='qualification':qw=m.work-start
        return finish('refused',str(ex))

@dataclass(frozen=True)
class ConflictVerification:
    ok:bool
    reason:str
    work:int

def verify_hypothetical_conflicts(binding,world,pin,query,laws,result,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method=None):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or method is not None and (type(method) is not str or method not in ('symbolic','exhaustive','branch','projected','structural_branch')):raise ValueError('bounded conflict verification')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not HypotheticalConflicts or result.complete is not True or result.pin!=pin or result.query!=query or result.target!=target or result.proposals!=proposals or type(result.method) is not str or result.method not in ('symbolic','exhaustive','branch','projected','structural_branch') or result.finite_declared_universe_only is not True or result.global_unsat_claim is not False or result.hkb_support_qualified is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.incompatible) is not tuple or len(result.incompatible)>hypothetical_budget.max_plans:raise _Refuse('invalid_conflict_result')
        for z in result.incompatible:
            m.charge()
            if type(z) is not IncompatibleSubset or type(z.proposal_ids) is not tuple or not all(type(x) is str for x in z.proposal_ids) or type(z.witness) is not ConflictWitness or z.epistemic_status!='incompatible_in_declared_current_overlay_only' or z.execution_permitted is not False or z.write_permitted is not False:
                raise _Refuse('invalid_incompatible_subset')
            w=z.witness
            if type(w.kind) is not str or w.kind not in ('proposal_touched_functional_slot','reachable_functional_guard') or type(w.subject) is not str or type(w.predicate) is not str or w.state is not None and type(w.state) is not ProductState or w.law is not None and type(w.law) is not str or type(w.path) is not tuple or type(w.values) is not tuple or type(w.triggering_proposal_ids) is not tuple or not all(type(x) is str for x in w.triggering_proposal_ids):
                raise _Refuse('invalid_conflict_witness_type')
            m.charge(len(w.triggering_proposal_ids))
            def receipts(rs):
                if type(rs) is not tuple:raise _Refuse('invalid_conflict_receipts')
                m.charge(len(rs))
                if not all(type(x) is Receipt and all(type(v) is str for v in (x.id,x.source,x.version,x.scope_version)) for x in rs):raise _Refuse('invalid_conflict_source')
            for val in w.values:
                m.charge()
                if type(val) is not ConflictValue or type(val.object) is not str or type(val.selected_proposal_ids) is not tuple or not all(type(x) is str for x in val.selected_proposal_ids):raise _Refuse('invalid_conflict_value')
                m.charge(len(val.selected_proposal_ids));receipts(val.actual_receipts)
            for st in w.path:
                m.charge()
                if type(st) is not HypotheticalStep or type(st.state) is not ProductState or type(st.tail) is not ProductState or type(st.law) is not str or type(st.hops) is not tuple or len(st.hops)>4 or st.observed_seed is not None:raise _Refuse('invalid_conflict_path_step')
                for hop in (*st.hops,st.guard):
                    if hop is None:continue
                    m.charge()
                    if type(hop) is not HypotheticalHop or not all(type(x) is str for x in (hop.subject,hop.predicate,hop.object)) or hop.proposal_id is not None and type(hop.proposal_id) is not str:raise _Refuse('invalid_conflict_path_hop')
                    receipts(hop.actual_receipts)
        replay=minimal_hypothetical_conflicts(binding,world,pin,query,laws,target=target,proposals=proposals,total_work_units=total_work_units-m.work,declared_universe=declared_universe,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method=result.method if method is None else method)
        if not replay.complete:return ConflictVerification(False,replay.reason,m.work+replay.work)
        ok=(result.status,result.reason,result.current_goal_status,result.incompatible)==(replay.status,replay.reason,replay.current_goal_status,replay.incompatible)
        return ConflictVerification(ok,'independent_complete_conflict_family_replay' if ok else 'conflict_family_replay_mismatch',m.work+replay.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return ConflictVerification(False,str(ex),m.work)
