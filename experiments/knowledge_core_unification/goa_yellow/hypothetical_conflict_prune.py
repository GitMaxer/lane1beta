"""Optional *joint* finite conflicts + completion search, current same-call only.

Uses the complete independently verified incompatible-mask family from this
same current call. A support containing a conflict subset cannot survive
any addition-only extension in the admitted right-regular grammar. Prune
such supports during forward and independent reverse positive derivability
closure. This does not act on any proposal or cache authority across calls.
Both full conflict and full valid-plan results required; caps return neither.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from .hypothetical_conflicts import minimal_hypothetical_conflicts,HypotheticalConflicts
from .regular_hypothetical import (minimal_hypothetical_completion,HypotheticalBudget,
    CompletionPlan,_Slots,_Meter,_insert,_put,_by,_literal,_overlay_witness,_verify_witness)
from .regular_recursive import regular_recursive,verify_regular,ProductState
from .recursive_reasoning import _Stop,_Refuse,RecursiveBudget
from .law_catalog import CatalogBudget
from .proofs import MAX_WORK

@dataclass(frozen=True)
class JointHypotheticalDiagnostic:
    status:str
    reason:str
    conflicts:HypotheticalConflicts|None
    plans:tuple[CompletionPlan,...]
    completion_status:str
    work:int
    conflict_work:int
    current_base_work:int
    plan_work:int
    pruned_masks:int
    complete:bool
    method:str
    possible_worlds_complete:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Cuts:
    def __init__(self,family,proposals,m):
        self.m=m;self.singles=0;self.pairs=set();self.long=[];self.empty=False;self.pruned=0;bits={p.id:1<<i for i,p in enumerate(proposals)};m.charge(len(bits))
        for z in family:
            m.charge(1+len(z.proposal_ids));mask=0
            for k in z.proposal_ids:
                if k not in bits:raise _Refuse('foreign_current_conflict_id')
                mask|=bits[k]
            if not mask:self.empty=True
            elif mask.bit_count()==1:self.singles|=mask
            elif mask.bit_count()==2:self.pairs.add(mask)
            else:self.long.append(mask)
    def bad(self,mask):
        m=self.m;m.charge()
        if self.empty or mask&self.singles:self.pruned+=1;return True
        if self.pairs:
            bits=[];z=mask
            while z:m.charge();bit=z&-z;bits.append(bit);z^=bit
            for i,a in enumerate(bits):
                for b in bits[i+1:]:
                    m.charge()
                    if a|b in self.pairs:self.pruned+=1;return True
        for z in self.long:
            m.charge()
            if z&mask==z:self.pruned+=1;return True
        return False

def _safe_paths(s,subject,p,initial,m,b,cuts):
    front={subject:set(initial)}
    if p.guard:
        gp,gv=p.guard;options=s.positive(subject,gp).get(gv,());f={}
        for mask in initial:
            for g in options:
                z=mask|g
                if not cuts.bad(z):_put(f,subject,z,m,b,b.max_prefix_entries)
        front=f
    for role in p.prefix:
        nxt={};entries=0
        for u,ms in front.items():
            for v,vs in s.positive(u,role).items():
                for x in ms:
                    for y in vs:
                        z=x|y
                        if not cuts.bad(z) and _put(nxt,v,z,m,b,b.max_prefix_entries):entries+=1
                        if entries>b.max_prefix_entries:raise _Stop('safe_prefix_mask_limit')
        front=nxt
        if not front:break
    return front

def _forward(s,productions,root,target,b,m,cuts):
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('safe_forward_root_limit')
    by=_by(productions,m);table={root:{0}};todo=deque([(root,0)]);out=set();states=1
    while todo:
        x,mask=todo.popleft();m.charge()
        if mask not in table[x]:continue
        for v in s.positive(x.subject,x.predicate).get(target,()):
            z=mask|v
            if not cuts.bad(z):_insert(out,z,m,b)
        for p in by[x.predicate]:
            m.charge();front=_safe_paths(s,x.subject,p,(mask,),m,b,cuts)
            if p.tail is None:
                for z in front.get(target,()):_insert(out,z,m,b)
            else:
                for v,ms in front.items():
                    y=ProductState(v,p.tail)
                    for z in ms:
                        if _put(table,y,z,m,b,b.max_product_states):
                            states+=1
                            if states>b.max_symbolic_states:raise _Stop('safe_forward_state_limit')
                            todo.append((y,z))
    return frozenset(out)

def _reverse(s,productions,root,target,b,m,cuts):
    # Independent transition-local support projection + suffix union LFP.
    if min(b.max_product_states,b.max_symbolic_states,b.max_masks_per_bucket)<1:raise _Stop('safe_reverse_root_limit')
    by=_by(productions,m);todo=deque([root]);seen={root};parents=defaultdict(dict);accept=defaultdict(set);entries=0
    while todo:
        x=todo.popleft();m.charge()
        for v in s.positive(x.subject,x.predicate).get(target,()):
            if not cuts.bad(v):_insert(accept[x],v,m,b)
        for p in by[x.predicate]:
            m.charge();front={x.subject:{0}}
            if p.guard:
                gp,gv=p.guard;gs=s.positive(x.subject,gp).get(gv,());front={x.subject:{z for z in gs if not cuts.bad(z)}} if gs else {}
            for role in p.prefix:
                nxt={};count=0
                for u,ms in front.items():
                    for v,vs in s.positive(u,role).items():
                        for a in ms:
                            for d in vs:
                                z=a|d
                                if not cuts.bad(z) and _put(nxt,v,z,m,b,b.max_prefix_entries):count+=1
                                if count>b.max_prefix_entries:raise _Stop('safe_reverse_prefix_limit')
                front=nxt
                if not front:break
            if p.tail is None:
                for z in front.get(target,()):_insert(accept[x],z,m,b)
            else:
                for v,ms in front.items():
                    if not ms:continue
                    y=ProductState(v,p.tail);m.charge()
                    if y not in seen:
                        if len(seen)>=b.max_product_states:raise _Stop('safe_reverse_product_limit')
                        seen.add(y);todo.append(y)
                    for z in ms:
                        if _insert(parents[y].setdefault(x,set()),z,m,b):
                            entries+=1
                            if entries>b.max_symbolic_states:raise _Stop('safe_reverse_transition_limit')
    table=defaultdict(set);agenda=deque();states=0
    for x,ms in accept.items():
        for z in ms:
            if _insert(table[x],z,m,b):
                states+=1
                if states>b.max_symbolic_states:raise _Stop('safe_reverse_state_limit')
                agenda.append((x,z))
    while agenda:
        y,mask=agenda.popleft();m.charge()
        if mask not in table[y]:continue
        for x,edges in parents[y].items():
            for e in edges:
                z=mask|e
                if not cuts.bad(z) and _insert(table[x],z,m,b):
                    states+=1
                    if states>b.max_symbolic_states:raise _Stop('safe_reverse_state_limit')
                    agenda.append((x,z))
    return frozenset(table[root])

def joint_hypothetical_conflicts_and_completion(binding,world,pin,query,laws,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method='pruned'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(method) is not str or method not in ('pruned','separate','separate_branch'):raise ValueError('bounded joint finite hypothetical diagnostic required')
    c=minimal_hypothetical_conflicts(binding,world,pin,query,laws,target=target,proposals=proposals,total_work_units=total_work_units,declared_universe=declared_universe,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method='projected')
    base=plan=pruned=0
    def out(status,reason,plans=(),cs='unqualified',complete=False):
        result=JointHypotheticalDiagnostic(status,reason,c if complete else None,plans,cs,c.work+base+plan,c.work,base,plan,pruned,complete,method)
        assert result.work<=total_work_units
        return result
    if not c.complete:return out(c.status,'conflicts:'+c.reason)
    if c.current_goal_status=='conflict_refused':return out('joint_diagnostic_complete','current_actual_conflict_no_completion_admitted',cs='current_conflict_refused',complete=True)
    if c.current_goal_status!='unknown':return out('joint_diagnostic_complete','actual_current_goal_present',cs='current_goal_present',complete=True)
    if method in ('separate','separate_branch'):
        a=minimal_hypothetical_completion(binding,world,pin,query,laws,target=target,proposals=proposals,total_work_units=total_work_units-c.work,declared_universe=declared_universe,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method='branch' if method=='separate_branch' else 'symbolic')
        plan=a.work
        if not a.complete:return out(a.status,'completion:'+a.reason)
        return out('joint_diagnostic_complete','separately_complete_current_families',a.plans,a.status,True)
    m=None
    try:
        # Same exact ordinary current base proof as the strong separate
        # comparison; no hidden reuse of current conflict diagnostic proof.
        r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-c.work,budget.max_work_units)),catalog_budget=catalog_budget);base=r.work
        if not r.complete:return out(r.status,r.reason)
        v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-c.work-base,budget.max_work_units)),catalog_budget=catalog_budget);base+=v.work
        if not v.ok:return out('deferred',v.reason)
        m=_Meter(total_work_units-c.work-base);m.charge(len(r.values))
        if target in {x.object for x in r.values}:raise _Refuse('unexpected_current_goal_present')
        s=_Slots(world,pin,proposals,hypothetical_budget,m);ind=_Slots(world,pin,proposals,hypothetical_budget,m)
        cuts=_Cuts(c.incompatible,proposals,m);icuts=_Cuts(c.incompatible,proposals,m)
        root=ProductState(query.subject,query.predicate)
        a=_forward(s,r.productions,root,target,hypothetical_budget,m,cuts)
        z=_reverse(ind,r.productions,root,target,hypothetical_budget,m,icuts)
        pruned=cuts.pruned+icuts.pruned
        if a!=z or 0 in a:raise _Refuse('pruned_positive_family_mismatch')
        if len(a)>hypothetical_budget.max_plans:raise _Stop('joint_plan_limit')
        keys={p.key for p in r.productions};m.charge(len(keys)+len(laws))
        fit=any(any(scope==pin.context for scope,_ in law.fit_versions) for law in laws if law.key in keys);m.charge(sum(len(l.fit_versions) for l in laws if l.key in keys))
        plans=[];m.charge(len(a)*(1+len(a).bit_length()))
        for mask in sorted(a):
            if cuts.bad(mask):raise _Refuse('incompatible_mask_retained')
            independent=_literal(ind,r.productions,root,mask,hypothetical_budget,m)
            producer=_overlay_witness(s,r.productions,root,target,mask,hypothetical_budget,m)
            if independent.conflict or (producer.conflict,producer.values,producer.states)!=(independent.conflict,independent.values,independent.states) or target not in independent.values:raise _Refuse('joint_strict_overlay_mismatch')
            _verify_witness(ind,r.productions,root,target,mask,producer.witness,m,hypothetical_budget)
            plans.append(CompletionPlan(s.ids(mask),producer.witness,fit))
        plan=m.work
        return out('joint_diagnostic_complete','complete_current_conflict_cut_pruned_family',tuple(plans),'minimal_hypothetical_completions' if plans else 'no_completion_in_declared_finite_universe',True)
    except _Stop as ex:
        plan=m.work if m is not None else 0;return out('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        plan=m.work if m is not None else 0;return out('refused',str(ex))

@dataclass(frozen=True)
class JointVerification:
    ok:bool
    reason:str
    work:int

def verify_joint_hypothetical_diagnostic(binding,world,pin,query,laws,result,*,target,proposals,total_work_units,declared_universe=False,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),method='separate'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(method) is not str or method not in ('pruned','separate','separate_branch'):raise ValueError('bounded joint replay required')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not JointHypotheticalDiagnostic or result.complete is not True or result.possible_worlds_complete is not False or result.hkb_support_qualified is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.conflicts) is not HypotheticalConflicts or type(result.plans) is not tuple:
            raise _Refuse('invalid_joint_diagnostic')
        if result.conflicts.pin!=pin or result.conflicts.query!=query or result.conflicts.target!=target or result.conflicts.proposals!=proposals or len(result.plans)>hypothetical_budget.max_plans:raise _Refuse('foreign_joint_current_universe')
        for p in result.plans:
            m.charge()
            if type(p) is not CompletionPlan or type(p.proposal_ids) is not tuple or not all(type(x) is str for x in p.proposal_ids) or type(p.witness) is not tuple or p.execution_permitted is not False or p.write_permitted is not False or p.hkb_support_qualified is not False:raise _Refuse('invalid_joint_completion_plan')
        r=joint_hypothetical_conflicts_and_completion(binding,world,pin,query,laws,target=target,proposals=proposals,total_work_units=total_work_units-m.work,declared_universe=declared_universe,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method=method)
        if not r.complete:return JointVerification(False,r.reason,m.work+r.work)
        ok=(result.conflicts,result.completion_status,result.plans)==(r.conflicts,r.completion_status,r.plans)
        return JointVerification(ok,'independent_joint_current_exact_replay' if ok else 'joint_replay_mismatch',m.work+r.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return JointVerification(False,str(ex),m.work)
