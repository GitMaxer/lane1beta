"""Bounded local-repair disambiguation question planner.

Input must pass independent current complete repair (or exact perspective)
certificate again. Questions are only actual observed conflicting slots and
actual current alternatives. Objective: minimize worst number of remaining
repair-outcome signatures, then uniform *structural* assignment-weighted
residual, then weighted question count. Counts are not truth probabilities.
No external contact, HKB repair, source authority, or native/write permission.
"""
from dataclasses import dataclass,asdict,replace
from functools import reduce
from math import log2,prod
from hashlib import sha256
import json
from .proofs import MAX_WORK
from .law_catalog import CatalogBudget
from .repair_reasoning import RepairBudget,RepairAnalysis,SlotEvidence,verify_repair_analysis
from .repair_perspective import PerspectiveResult,PerspectiveHypothesis,verify_perspective

@dataclass(frozen=True)
class QuestionBudget:
    max_work_units:int=100000
    max_questions:int=2
    max_slots:int=16
    max_cases:int=2048
    max_outcomes:int=2048
    max_states:int=32768
    max_plan_nodes:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_work_units>MAX_WORK or self.max_questions>4 or self.max_slots>32 or self.max_cases>8192 or self.max_outcomes>8192 or self.max_states>262144 or self.max_plan_nodes>32768:raise ValueError('hard cap')

@dataclass(frozen=True,order=True)
class Outcome:
    status:str
    endpoints:tuple[str,...]
    conflict_slot:tuple[str,str]|None=None
    conflict_values:tuple[str,...]=()

@dataclass(frozen=True)
class QuestionNode:
    id:int
    slot:tuple[str,str]|None
    assignments:int
    outcome_count:int
    outcomes:tuple[Outcome,...]
    answers:tuple[tuple[str,int],...]
    worst_residual:int
    weighted_residual:int
    weighted_questions:int

@dataclass(frozen=True)
class QuestionPlan:
    status:str
    reason:str
    method:str
    scope:str
    pin:object
    query:object
    hypothesis:PerspectiveHypothesis|None
    questions:tuple[SlotEvidence,...]
    nodes:tuple[QuestionNode,...]
    root_id:int|None
    initial_outcomes:int
    structural_assignments:int
    worst_residual:int|None
    weighted_residual:int|None
    weighted_questions:int|None
    work:int
    input_verification_work:int
    planning_work:int
    states:int
    plan_complete:bool
    optimal:bool
    optimality_basis:str="none"
    truth_probability:bool=False
    source_authority:bool=False
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class _Stop(Exception):pass
class _Invalid(Exception):pass

@dataclass(frozen=True)
class _Decision:
    score:tuple[int,int,int]
    slot:int|None
    children:tuple[tuple[str,object],...]=()

class _Planner:
    def __init__(self,analysis,budget,method,verification_work=0):
        self.a,self.b,self.method=analysis,budget,method;self.work=verification_work;self.initial_work=verification_work;self.states=0;self.slots=();self.keys=();self.options=();self.cards=();self.assigned=[];self.multiplicities=[];self.outcomes=();self.case_outcomes=[];self.filters=[];self.memo={};self.stats_cache={};self.nodes=[];self.used_slots=set()
    def charge(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Stop('work_limit')
        self.work+=n
    def state(self):
        self.charge()
        if self.states>=self.b.max_states:raise _Stop('state_limit')
        self.states+=1
    def bits(self,mask):
        while mask:
            self.charge(max(1,(mask.bit_length()+63)//64));bit=mask&-mask;yield bit.bit_length()-1;mask^=bit
    def setup(self):
        a=self.a
        if len(a.cases)>self.b.max_cases:raise _Stop('case_limit')
        fixed={(c.subject,c.predicate) for c in a.fixed_choices};self.charge(len(a.slots)+len(fixed));self.slots=tuple(s for s in a.slots if s.conflict and (s.subject,s.predicate) not in fixed)
        if len(self.slots)>self.b.max_slots:raise _Stop('slot_limit')
        self.keys=tuple((s.subject,s.predicate) for s in self.slots);lookup={k:i for i,k in enumerate(self.keys)};self.options=tuple(tuple(v for v,_ in s.groups) for s in self.slots);self.cards=tuple(len(vs) for vs in self.options)
        self.charge(sum(self.cards)+len(self.keys));n=len(a.cases);self.words=max(1,(n+63)//64);self.charge(self.words);self.full=(1<<n)-1
        if n==0:raise _Invalid('no_admissible_repair_cases')
        # Start each filter with cases that never constrain this slot (all
        # choices compatible), add cases explicitly choosing each value.
        specific=[{v:0 for v in vs} for vs in self.options];mentioned=[0]*len(self.keys);outmap={}
        for i,c in enumerate(a.cases):
            self.charge(1+self.words+len(c.choices)+len(c.values));mask=0;bit=1<<i
            for ch in c.choices:
                j=lookup.get((ch.subject,ch.predicate))
                if j is None:continue
                if ch.object not in specific[j]:raise _Invalid('invalid_observed_choice')
                self.charge(2*self.words);mask|=1<<j;mentioned[j]|=bit;specific[j][ch.object]|=bit
            self.assigned.append(mask);self.multiplicities.append(c.multiplicity)
            if c.conflict is not None:
                self.charge(len(c.conflict[2]));out=Outcome(c.status,(),c.conflict[:2],tuple(v for v,_ in c.conflict[2]))
            else:out=Outcome(c.status,tuple(v for v,_ in c.values))
            if out not in outmap:
                if len(outmap)>=self.b.max_outcomes:raise _Stop('outcome_limit')
                outmap[out]=len(outmap)
            self.case_outcomes.append(outmap[out])
        self.outcomes=tuple(outmap);self.outwords=max(1,(len(self.outcomes)+63)//64)
        for j,vs in enumerate(self.options):
            self.charge(self.words);unmentioned=self.full^mentioned[j];self.filters.append(tuple((v,unmentioned|specific[j][v]) for v in vs));self.charge(self.words*len(vs))
        if sum(self.multiplicities)!=a.repair_assignments:raise _Invalid('structural_count_mismatch')
    def stats(self,mask,asked):
        self.charge();key=mask,asked
        if key in self.stats_cache:return self.stats_cache[key]
        if len(self.stats_cache)>=self.b.max_states:raise _Stop('statistics_state_limit')
        counts={};outmask=0;total=0
        for i in self.bits(mask):
            div=1
            for j in self.bits(asked & ~self.assigned[i]):div*=self.cards[j]
            m=self.multiplicities[i]
            if m%div:raise _Invalid('nonintegral_cylinder_count')
            k=m//div;o=self.case_outcomes[i];self.charge(self.outwords+1);outmask|=1<<o;counts[o]=counts.get(o,0)+k;total+=k
        if not total:raise _Invalid('empty_conditioned_partition')
        self.charge(len(counts));r=(total,len(counts),outmask,tuple(counts.items()));self.stats_cache[key]=r;return r
    def branches(self,mask,asked,j):
        out=[];total,_,_,_=self.stats(mask,asked);newasked=asked|(1<<j);summed=0;changed=False
        for value,f in self.filters[j]:
            self.charge(self.words);child=mask&f
            if not child:raise _Invalid('missing_observed_answer_partition')
            changed|=child!=mask;ct,_,_,_=self.stats(child,newasked);summed+=ct;out.append((value,child,newasked))
        if summed!=total:raise _Invalid('answer_count_mismatch')
        return tuple(out) if changed else ()
    def stop(self,mask,asked):
        count,ambiguity,_,_=self.stats(mask,asked);return _Decision((ambiguity,ambiguity*count,0),None)
    def combine(self,slot,children,mask,asked):
        count,_,_,_=self.stats(mask,asked);self.charge(len(children));score=(max(c.score[0] for _,c in children),sum(c.score[1] for _,c in children),count+sum(c.score[2] for _,c in children));return _Decision(score,slot,children)
    def exact(self,mask,asked,depth):
        self.charge();key=mask,asked,depth
        if key in self.memo:return self.memo[key]
        self.state();best=self.stop(mask,asked)
        if depth and best.score[0]>1:
            for j in range(len(self.keys)):
                self.charge()
                if asked>>j&1:continue
                branches=self.branches(mask,asked,j)
                if not branches:continue
                children=[]
                for v,m,a in branches:
                    child=self.exact(m,a,depth-1);children.append((v,child))
                    # Safe minimax pruning: a single worse branch cannot
                    # improve this incumbent, irrespective of other branches.
                    if child.score[0]>best.score[0]:break
                if len(children)!=len(branches):continue
                cand=self.combine(j,tuple(children),mask,asked)
                if cand.score<best.score:best=cand
        self.memo[key]=best;return best
    def entropy_score(self,branches):
        # Uniform structural count only; this ranks a greedy heuristic, never
        # labels a source or outcome probable. Exact residual score remains
        # integer and separate from this floating-point heuristic.
        value=0.0
        for _,m,a in branches:
            total,_,_,counts=self.stats(m,a);self.charge(1+len(counts));value+=total*log2(total)-sum(n*log2(n) for _,n in counts)
        return value
    def greedy(self,mask,asked,depth):
        self.state();stop=self.stop(mask,asked)
        if not depth or stop.score[0]<=1:return stop
        best=None;choice=None;bestbranches=()
        for j in range(len(self.keys)):
            self.charge()
            if asked>>j&1:continue
            bs=self.branches(mask,asked,j)
            if not bs:continue
            cand=self.combine(j,tuple((v,self.stop(m,a)) for v,m,a in bs),mask,asked)
            if self.method=='greedy_information':score=(self.entropy_score(bs),cand.score[0],cand.score[1],j)
            elif self.method=='slot_degree':
                degree=0
                for i in self.bits(mask):degree+=bool(self.assigned[i]>>j&1)
                score=(-degree,cand.score[0],cand.score[1],j)
            else:score=(*cand.score,j)
            if best is None or score<best:best=score;choice=j;bestbranches=bs
        if choice is None:return stop
        children=tuple((v,self.greedy(m,a,depth-1)) for v,m,a in bestbranches);candidate=self.combine(choice,children,mask,asked)
        # Never ask an unnecessary question if the completed greedy subtree
        # doesn't improve primary/secondary actual residual outcome metrics.
        return candidate if candidate.score<stop.score else stop
    def materialize(self,d,mask,asked):
        if len(self.nodes)>=self.b.max_plan_nodes:raise _Stop('plan_node_limit')
        self.state();total,ambiguity,outmask,_=self.stats(mask,asked);outs=tuple(sorted(self.outcomes[i] for i in self.bits(outmask)));self.charge(len(outs)*(1+len(outs).bit_length()));i=len(self.nodes);self.nodes.append(None);answers=[]
        if d.slot is not None:
            self.used_slots.add(d.slot);bs=self.branches(mask,asked,d.slot)
            if len(bs)!=len(d.children):raise _Invalid('plan_shape')
            for (v,m,a),(vv,child) in zip(bs,d.children):
                if v!=vv:raise _Invalid('plan_answer')
                answers.append((v,self.materialize(child,m,a)))
        self.charge(len(answers));self.nodes[i]=QuestionNode(i,None if d.slot is None else self.keys[d.slot],total,ambiguity,outs,tuple(answers),*d.score);return i

def _input(binding,world,laws,source,pin,query,hypothesis,repair_budget,catalog_budget,cap):
    rb=replace(repair_budget,max_work_units=min(cap,repair_budget.max_work_units))
    if type(source) is RepairAnalysis:
        if hypothesis is not None:return None,0,'unexpected_hypothesis','unconditioned_local_repair'
        v=verify_repair_analysis(binding,world,laws,source,pin=pin,query=query,budget=rb,catalog_budget=catalog_budget,completeness_mode='partition')
        return (source if v.ok else None),v.work,v.reason,'unconditioned_local_repair'
    if type(source) is PerspectiveResult:
        if type(hypothesis) is not PerspectiveHypothesis:return None,0,'explicit_hypothesis_required','conditioned_local_repair'
        v=verify_perspective(binding,world,laws,source,pin=pin,query=query,hypothesis=hypothesis,budget=rb,catalog_budget=catalog_budget)
        return (source.analysis if v.ok and source.admissible else None),v.work,v.reason if source.admissible or not v.ok else 'no_admissible_hypothesis','conditioned_local_repair'
    return None,0,'complete_repair_certificate_required','unknown'

def plan_questions(binding,world,laws,source,*,pin,query,hypothesis=None,budget=QuestionBudget(),repair_budget=RepairBudget(),catalog_budget=CatalogBudget(),method='exact'):
    if method not in ('exact','exact_capacity','greedy_minimax','greedy_information','slot_degree'):raise ValueError('invalid question planner')
    a,used,reason,scope=_input(binding,world,laws,source,pin,query,hypothesis,repair_budget,catalog_budget,budget.max_work_units)
    if a is None:return QuestionPlan('hypothesis' if 'limit' in reason or 'incomplete' in reason else 'refused',reason,method,scope,pin,query,hypothesis,(),(),None,0,0,None,None,None,used,used,0,0,False,False)
    p=_Planner(a,budget,method,used);initial=total=0
    try:
        p.setup();total,initial,_,_=p.stats(p.full,0)
        basis='none';is_exact=method in ('exact','exact_capacity')
        if method=='exact_capacity':
            # Exact elementary capacity lower bound. If a depth-d tree with
            # arity <=C covers N=B*C^d distinct outcomes at worst B, it must
            # have exactly C^d leaves, each B disjoint outcomes, every leaf
            # at depth d. Thus both weighted tie-break objectives are fixed.
            p.charge(1+len(p.cards));arity=max(p.cards,default=1);leaves=arity**budget.max_questions
            if budget.max_questions and arity>1 and len(p.cards)>=budget.max_questions and initial>=leaves and initial%leaves==0:
                candidate=p.greedy(p.full,0,budget.max_questions);lower=(initial//leaves,(initial//leaves)*total,total*budget.max_questions)
                if candidate.score==lower:d=candidate;basis='capacity_bound'
                else:d=p.exact(p.full,0,budget.max_questions);basis='exhaustive_dp'
            else:d=p.exact(p.full,0,budget.max_questions);basis='exhaustive_dp'
        elif method=='exact':d=p.exact(p.full,0,budget.max_questions);basis='exhaustive_dp'
        else:d=p.greedy(p.full,0,budget.max_questions)
        root=p.materialize(d,p.full,0);p.charge(len(p.used_slots)*(1+len(p.used_slots).bit_length()));questions=tuple(p.slots[j] for j in sorted(p.used_slots))
        status='no_question' if d.slot is None else 'exact' if is_exact else 'greedy'
        return QuestionPlan(status,'structural_repair_outcome_disambiguation_only',method,scope,pin,query,hypothesis,questions,tuple(p.nodes),root,initial,total,*d.score,p.work,used,p.work-used,p.states,True,is_exact,basis)
    except _Stop as ex:return QuestionPlan('hypothesis',str(ex),method,scope,pin,query,hypothesis,(),(),None,initial,total,None,None,None,p.work,used,p.work-used,p.states,False,False)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as ex:return QuestionPlan('refused',str(ex),method,scope,pin,query,hypothesis,(),(),None,initial,total,None,None,None,p.work,used,p.work-used,p.states,False,False)

@dataclass(frozen=True)
class QuestionVerification:
    ok:bool
    reason:str
    work:int
    optimality_checked:bool=False

def verify_question_plan(binding,world,laws,source,plan,*,pin,query,hypothesis=None,budget=QuestionBudget(),repair_budget=RepairBudget(),catalog_budget=CatalogBudget(),check_optimal=False):
    """Independent exact case filtering/counts on the proposed decision tree.

    Optional exhaustive small optimum recomputation, no producer bitset/memo.
    A plan never asserts a truth probability or actual source resolution.
    """
    a,used,reason,scope=_input(binding,world,laws,source,pin,query,hypothesis,repair_budget,catalog_budget,budget.max_work_units)
    if a is None:return QuestionVerification(False,reason,used)
    work=used;states=0
    def charge(n=1):
        nonlocal work
        if work+n>budget.max_work_units:raise _Stop('work_limit')
        work+=n
    def tick():
        nonlocal states
        charge()
        if states>=budget.max_states:raise _Stop('state_limit')
        states+=1
    try:
        if type(plan) is not QuestionPlan or plan.method not in ('exact','exact_capacity','greedy_minimax','greedy_information','slot_degree') or plan.optimal!=(plan.method in ('exact','exact_capacity')) or plan.optimality_basis not in ('none','exhaustive_dp','capacity_bound') or plan.optimal!=(plan.optimality_basis!='none') or (plan.optimality_basis=='capacity_bound' and plan.method!='exact_capacity') or not plan.plan_complete or plan.pin!=pin or plan.query!=query or plan.hypothesis!=hypothesis or plan.scope!=scope or plan.truth_probability or plan.source_authority or plan.hkb_support or plan.execution_permitted or plan.write_permitted or plan.root_id!=0 or not plan.nodes:raise _Invalid('invalid_plan')
        if len(plan.nodes)>budget.max_plan_nodes or len(a.cases)>budget.max_cases:raise _Stop('shape_limit')
        fixed={(c.subject,c.predicate) for c in a.fixed_choices};slots={(s.subject,s.predicate):s for s in a.slots if s.conflict and (s.subject,s.predicate) not in fixed};charge(len(a.slots)+len(fixed));
        if len(slots)>budget.max_slots:raise _Stop('slot_limit')
        options={k:tuple(v for v,_ in s.groups) for k,s in slots.items()};rows=[]
        for c in a.cases:
            charge(1+len(c.choices)+len(c.values));choices={(x.subject,x.predicate):x.object for x in c.choices if (x.subject,x.predicate) in slots};out=Outcome(c.status,tuple(v for v,_ in c.values),None if c.conflict is None else c.conflict[:2],() if c.conflict is None else tuple(v for v,_ in c.conflict[2]));rows.append((choices,c.multiplicity,out))
        def stats(indices,asked):
            count=0;outs=set()
            for i in indices:
                c,m,o=rows[i];charge(1+len(asked));div=prod(len(options[k]) for k in asked if k not in c)
                if m%div:raise _Invalid('nonintegral_structural_count')
                count+=m//div;outs.add(o)
            if not count:raise _Invalid('empty_answer_branch')
            charge(len(outs)*(1+len(outs).bit_length()));return count,tuple(sorted(outs))
        def split(indices,k,v):
            out=[]
            for i in indices:
                charge();c=rows[i][0]
                if k not in c or c[k]==v:out.append(i)
            return out
        seen=set();used_slots=set()
        def walk(i,indices,asked):
            tick()
            if type(i) is not int or not 0<=i<len(plan.nodes) or i in seen:raise _Invalid('cyclic_or_missing_node')
            seen.add(i);n=plan.nodes[i];count,outs=stats(indices,asked);ambiguity=len(outs)
            if type(n) is not QuestionNode or n.id!=i or n.assignments!=count or n.outcome_count!=ambiguity or n.outcomes!=outs:raise _Invalid('node_statistics_mismatch')
            if n.slot is None:
                if n.answers:raise _Invalid('terminal_answers')
                score=(ambiguity,ambiguity*count,0)
            else:
                k=n.slot
                if k not in slots or k in asked or len(asked)>=budget.max_questions or tuple(v for v,_ in n.answers)!=options[k]:raise _Invalid('invalid_question_or_answer')
                used_slots.add(k);scores=[];branch_total=0
                for v,j in n.answers:
                    if type(j) is not int or j<=i:raise _Invalid('nonforward_child')
                    sub=split(indices,k,v);score,ct=walk(j,sub,asked|{k});scores.append(score);branch_total+=ct
                if branch_total!=count:raise _Invalid('branch_count_mismatch')
                score=(max(x[0] for x in scores),sum(x[1] for x in scores),count+sum(x[2] for x in scores))
            if score!=(n.worst_residual,n.weighted_residual,n.weighted_questions):raise _Invalid('node_score_mismatch')
            return score,count
        indices=list(range(len(rows)));score,count=walk(0,indices,set());charge(len(seen)+len(used_slots)*(1+len(used_slots).bit_length()))
        if len(seen)!=len(plan.nodes) or tuple(slots[k] for k in sorted(used_slots))!=plan.questions or count!=plan.structural_assignments or plan.initial_outcomes!=plan.nodes[0].outcome_count or score!=(plan.worst_residual,plan.weighted_residual,plan.weighted_questions):raise _Invalid('plan_summary_mismatch')
        capacity_checked=False
        if plan.optimality_basis=='capacity_bound':
            charge(1+len(options));arity=max((len(vs) for vs in options.values()),default=1);leaves=arity**budget.max_questions;N=plan.initial_outcomes
            if not budget.max_questions or arity<=1 or len(options)<budget.max_questions or N<leaves or N%leaves or score!=(N//leaves,(N//leaves)*count,count*budget.max_questions):raise _Invalid('capacity_optimum_mismatch')
            capacity_checked=True
        elif check_optimal:
            def exhaustive(indices,asked,d):
                tick();count,outs=stats(indices,asked);best=(len(outs),count*len(outs),0)
                if not d or len(outs)<=1:return best
                for k,vs in options.items():
                    charge()
                    if k in asked:continue
                    groups=[split(indices,k,v) for v in vs]
                    if all(g==indices for g in groups):continue
                    children=[exhaustive(g,asked|{k},d-1) for g in groups];cand=(max(s[0] for s in children),sum(s[1] for s in children),count+sum(s[2] for s in children));best=min(best,cand)
                return best
            if not plan.optimal or exhaustive(indices,set(),budget.max_questions)!=score:raise _Invalid('optimality_mismatch')
        return QuestionVerification(True,'independent_capacity_optimum' if capacity_checked else 'independent_plan_counts_and_objective' if check_optimal else 'independent_plan_counts',work,check_optimal or capacity_checked)
    except (_Stop,_Invalid,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return QuestionVerification(False,str(ex),work,False)
