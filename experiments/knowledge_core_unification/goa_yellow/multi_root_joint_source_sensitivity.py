"""Finite explicit multi-label exclusion sensitivity over current typed roots.

Each caller-named scenario removes eligibility of observed rows with any
named source label in that finite set (optional explicitly distinct rule
source policy). Strict unfiltered actual current conflict/fit before masking.
Complete exact per-root observed/conditional/unknown scenario outcomes and
selected ordered actual source witnesses. Joint-only loss relative to all
explicitly supplied constituent singleton checks, not causal dependence,
empirical independence, global minimal cuts, HKB deletion or truth promotion.
"""
from dataclasses import dataclass,replace
from collections import defaultdict
from .proofs import Query,MAX_WORK
from .law_catalog import CatalogBudget,CatalogPin
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .regular_recursive import ProductState,_Ineligible
from .regular_why_not import _Meter
from .multi_root_regular import (_Multi,_queries,_bits,MultiRootRegularResult,verify_multi_root_regular)
from .multi_root_source_sensitivity import (_Source,_Dag,_independent_graph,_independent_forward,_check_groups,
    SourceRootOutcome,SourceRootValue,SourceWitnessGroup,_text)

@dataclass(frozen=True)
class JointSourceBudget:
    max_scenarios:int=128
    max_labels:int=128
    max_set_size:int=4
    max_expansion:int=262144
    max_groups:int=32768
    max_output:int=32768
    max_rank:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()) or self.max_scenarios>256 or self.max_labels>256 or self.max_set_size>8 or self.max_expansion>524288 or self.max_groups>131072 or self.max_output>131072 or self.max_rank>4096:raise ValueError('invalid joint source caps')

@dataclass(frozen=True)
class JointSourceValueSummary:
    object:str
    available:int
    observed:int
    conditional:int
    survives_every_declared_scenario:bool
    observed_every_declared_scenario:bool
    joint_only_loss_indices:tuple[int,...]

@dataclass(frozen=True)
class JointSourceRootSummary:
    query:Query
    current_values:tuple[JointSourceValueSummary,...]

@dataclass(frozen=True)
class MultiRootJointSourceResult:
    pin:CatalogPin
    queries:tuple[Query,...]
    scenarios:tuple[tuple[str,...],...]
    policy:str
    base:MultiRootRegularResult
    outcomes:tuple[SourceRootOutcome,...]
    singleton_covered_joint_indices:tuple[int,...]
    summaries:tuple[JointSourceRootSummary,...]
    groups:tuple[SourceWitnessGroup,...]
    method:str
    complete:bool
    finite_declared_scenarios_only:bool=True
    global_minimal_cuts_claimed:bool=False
    hkb_support_qualified:bool=False
    source_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class MultiRootJointSourceCertified:
    status:str
    reason:str
    result:MultiRootJointSourceResult|None
    work:int
    base_work:int
    read_work:int
    verification_work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class MultiRootJointSourceVerification:
    ok:bool
    reason:str
    work:int

@dataclass(frozen=True)
class SelectedJointSourceWitness:
    query:Query
    target:str
    excluded_sources:tuple[str,...]
    steps:tuple[SourceWitnessGroup,...]
    work:int
    complete:bool
    reason:str
    execution_permitted:bool=False
    write_permitted:bool=False


def _scenario_input(queries,scenarios,policy,b,charge):
    charge(1+len(queries) if type(queries) is tuple else 1);_queries(queries)
    if type(scenarios) is not tuple or not 1<=len(scenarios)<=b.max_scenarios:raise _Refuse('explicit_bounded_source_scenarios_required')
    labels=set();seen=set();joint=False;charge(len(scenarios))
    for z in scenarios:
        if type(z) is not tuple or not 1<=len(z)<=b.max_set_size or not all(_text(x) for x in z):raise _Refuse('explicit_bounded_named_exclusion_set_required')
        charge(len(z)*(1+len(z).bit_length()))
        if tuple(sorted(set(z)))!=z or z in seen:raise _Refuse('canonical_distinct_named_exclusion_sets_required')
        seen.add(z);labels.update(z);joint|=len(z)>1
        if len(labels)>b.max_labels:raise _Stop('joint_label_limit')
    if not joint:raise _Refuse('at_least_one_explicit_joint_exclusion_required')
    if type(policy) is not str or policy not in ('observations_only','observations_and_declared_law_sources'):raise _Refuse('explicit_joint_source_policy_required')


class _JointSource(_Source):
    """Existing exact graph/witness machinery under explicit finite sets.

    Source label incidence is no longer one bit: it is every named scenario
    which excludes the label. Actual observed endpoint availability is union
    of complements of those incidences for every actual row source. For sets
    of cardinality ≤k, at most k+1 distinct actual source labels can cover all
    scenarios; greedy selected receipt groups retain a disjoint valid witness
    choice for each scenario, without asserting source independence.
    """
    def __init__(self,e,scenarios,policy,b):
        self.e=e;self.labels=scenarios;self.policy=policy;self.b=b;self.word=max(1,(len(scenarios)+63)//64);self.all=(1<<len(scenarios))-1;self.bits={};self.expansion=0;self.charge(len(scenarios));self.observed={};self.src_slots={};self.path_cache={};self.law_mask={}
        for i,z in enumerate(scenarios):
            bit=1<<i
            for label in z:self.charge(self.word);self.bits[label]=self.bits.get(label,0)|bit
        for p in e.productions:
            l=e.actual_laws[p.key];m=self.all
            if policy=='observations_and_declared_law_sources':
                for g in l.sources:self.charge(self.word);m&=~self.bits.get(g,0)
            self.law_mask[p.key]=m;self.charge()
    def availability(self,rs):
        # Actual strict unfiltered gate already validated every row and all
        # reached conflicts. Ordered witness choices inspect as needed until
        # all named scenarios covered; any uncovered scenario is kept absent.
        seen=0;out=[];sources=set()
        for r in rs:
            self.tick()
            if r.source in sources:continue
            self.charge();sources.add(r.source);self.tick(self.word);m=(self.all&~self.bits.get(r.source,0))&~seen
            if m:out.append((m,r));seen|=m
            if seen==self.all:break
        return tuple(out)


def _summary(s,base,outcomes):
    # Compare only named constituent singleton scenarios that were supplied.
    # No automatic missing singleton run or global cut/minimality assertion.
    index={z:i for i,z in enumerate(s.labels)};s.charge(len(index));requirements={};joint_mask=0
    for i,z in enumerate(s.labels):
        s.charge(1+len(z))
        if len(z)>1 and all((v,) in index for v in z):
            requirements[i]=sum(1<<index[(v,)] for v in z);joint_mask|=1<<i;s.charge(s.word)
    covered=tuple(sorted(requirements));s.charge(len(covered)*(1+len(covered).bit_length()));out=[];count=0
    for old,current in zip(base.roots,outcomes):
        s.charge(1+len(old.values)+len(current.values));by={v.object:v for v in current.values};oldset={x.object for x in old.values};values=[]
        if old.query!=current.query or any(v not in oldset for v in by):raise _Refuse('joint_exclusion_cannot_add_endpoints')
        for v in old.values:
            s.tick(s.word);now=by.get(v.object);ob=now.observed if now else 0;co=now.conditional if now else 0;m=ob|co;loss=[]
            for i in _bits(joint_mask&~m):
                s.tick(s.word);required=requirements[i]
                if m&required==required:loss.append(i);count+=1
            # Bound all summary entries and reported loss index incidence.
            if count+len(values)>s.b.max_output:raise _Stop('joint_summary_limit')
            values.append(JointSourceValueSummary(v.object,m,ob,co,m==s.all,ob==s.all,tuple(loss)))
        count+=len(values)
        if count>s.b.max_output:raise _Stop('joint_summary_limit')
        out.append(JointSourceRootSummary(old.query,tuple(values)))
    return covered,tuple(out)


def _independent_summary(s,base,outcomes):
    """Independent transposed absence-set computation of joint-only losses.

    For each complete named joint J and explicit singleton i in J, let A_i
    be baseline target IDs absent under scenario i. Joint-only loss set is
    A_J minus the union of A_i for all constituents. This is equivalent to
    producer per-target tests, but independently computes opposite layout.
    """
    single={z[0]:i for i,z in enumerate(s.labels) if len(z)==1};s.charge(len(s.labels));covered=[];requirements={};needed=0
    for i,z in enumerate(s.labels):
        s.charge(1+len(z))
        if len(z)>1 and all(v in single for v in z):
            covered.append(i);requirements[i]=tuple(single[v] for v in z);needed|=1<<i
            for j in requirements[i]:s.charge(s.word);needed|=1<<j
    total=sum(len(r.values) for r in base.roots);s.charge(len(base.roots))
    if total>s.b.max_output:raise _Stop('joint_summary_limit')
    flat=[];spans=[];k=0
    for old,current in zip(base.roots,outcomes):
        s.charge(1+len(old.values)+len(current.values));by={v.object:v for v in current.values};oldset={x.object for x in old.values}
        if old.query!=current.query or any(v not in oldset for v in by):raise _Refuse('joint_exclusion_cannot_add_endpoints')
        start=k
        for v in old.values:
            now=by.get(v.object);ob=now.observed if now else 0;co=now.conditional if now else 0;m=ob|co;s.tick(s.word)
            flat.append((v.object,m,ob,co))
            k+=1
        spans.append((old.query,start,k))
    # Bounded 64-target tiles avoid repeatedly OR'ing an entire global
    # target bit vector for every absent scenario incidence. The exact
    # transposed Boolean formula is unchanged, with source mask iteration
    # and every target-tile operation charged. No persistent bitmap table.
    losses=defaultdict(list);count=total
    for start in range(0,total,64):
        absent=defaultdict(int);s.tick()
        for local,(_,m,_,_) in enumerate(flat[start:start+64]):
            s.tick(s.word)
            for i in _bits(needed&~m):s.tick(s.word);absent[i]|=1<<local
        for i in covered:
            m=absent[i];s.tick()
            if not m:continue
            for j in requirements[i]:s.tick();m&=~absent[j]
            for k in _bits(m):
                s.tick();count+=1
                if count>s.b.max_output:raise _Stop('joint_summary_limit')
                losses[start+k].append(i)
    output=[]
    for q,start,end in spans:
        values=[];s.charge(1+end-start)
        for k in range(start,end):
            v,m,ob,co=flat[k];s.charge(s.word);values.append(JointSourceValueSummary(v,m,ob,co,m==s.all,ob==s.all,tuple(losses[k])))
        output.append(JointSourceRootSummary(q,tuple(values)))
    return tuple(covered),tuple(output)


def verify_multi_root_joint_source_sensitivity(binding,world,pin,queries,laws,result,*,scenarios,policy,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),source_budget=JointSourceBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded joint source verification required')
    m=_Meter(total_work_units);bw=0;e=None
    def out(ok,reason):return MultiRootJointSourceVerification(ok,reason,m.work+bw+(e.engine.work if e is not None else 0))
    try:
        m.charge();_scenario_input(queries,scenarios,policy,source_budget,m.charge)
        if type(result) is not MultiRootJointSourceResult or type(result.pin) is not CatalogPin or result.pin!=pin or type(result.queries) is not tuple or result.queries!=queries or type(result.scenarios) is not tuple or result.scenarios!=scenarios or type(result.policy) is not str or result.policy!=policy or result.complete is not True or result.finite_declared_scenarios_only is not True or result.global_minimal_cuts_claimed is not False or result.hkb_support_qualified is not False or result.source_authority is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.method) is not str or result.method not in ('reverse','scenario_reverse','scenario_forward','root_scalar') or type(result.outcomes) is not tuple or len(result.outcomes)!=len(queries):raise _Refuse('invalid_joint_source_sensitivity_result')
        v=verify_multi_root_regular(binding,world,laws,result.base,pin=pin,queries=queries,budget=replace(budget,max_work_units=min(total_work_units-m.work,budget.max_work_units)),catalog_budget=catalog_budget);bw=v.work
        if not v.ok:return out(False,'strict_unfiltered_current_verification:'+v.reason)
        e=_Multi(binding,world,pin,queries,laws,replace(budget,max_work_units=min(total_work_units-m.work-bw,budget.max_work_units)),catalog_budget);e.preflight_multi();s=_JointSource(e,scenarios,policy,source_budget)
        e.charge(len(result.base.link_groups));states=dict.fromkeys(g.link.state for g in result.base.link_groups)
        accept,trans,direct=_independent_graph(s,states);expected=_independent_forward(s,states,accept,trans,direct)
        for x in result.outcomes:
            s.charge()
            if type(x) is not SourceRootOutcome or type(x.query) is not Query or type(x.values) is not tuple or len(x.values)>source_budget.max_output or type(x.statuses) is not tuple or len(x.statuses)!=len(scenarios):raise _Refuse('invalid_root_joint_source_outcome')
            for a in x.values:
                s.charge(s.word)
                if type(a) is not SourceRootValue or not _text(a.object) or type(a.observed) is not int or type(a.conditional) is not int or not 0<=a.observed<=s.all or not 0<=a.conditional<=s.all or a.observed&a.conditional or not a.observed|a.conditional:raise _Refuse('invalid_joint_source_root_membership')
        if result.outcomes!=expected:raise _Refuse('independent_joint_source_root_membership_mismatch')
        covered,summaries=_independent_summary(s,result.base,expected)
        if type(result.singleton_covered_joint_indices) is not tuple or not all(type(i) is int for i in result.singleton_covered_joint_indices) or type(result.summaries) is not tuple or len(result.summaries)!=len(queries):raise _Refuse('invalid_joint_summary_shape')
        for r in result.summaries:
            s.charge()
            if type(r) is not JointSourceRootSummary or type(r.query) is not Query or type(r.current_values) is not tuple or len(r.current_values)>source_budget.max_output:raise _Refuse('invalid_joint_root_summary')
            for a in r.current_values:
                if type(a) is JointSourceValueSummary and type(a.joint_only_loss_indices) is tuple and len(a.joint_only_loss_indices)>len(scenarios):raise _Refuse('joint_loss_index_limit')
                s.charge(1+len(a.joint_only_loss_indices) if type(a) is JointSourceValueSummary and type(a.joint_only_loss_indices) is tuple else 1)
                if type(a) is not JointSourceValueSummary or not _text(a.object) or any(type(v) is not int for v in (a.available,a.observed,a.conditional)) or type(a.survives_every_declared_scenario) is not bool or type(a.observed_every_declared_scenario) is not bool or type(a.joint_only_loss_indices) is not tuple or not all(type(j) is int for j in a.joint_only_loss_indices):raise _Refuse('invalid_joint_value_summary')
        if result.singleton_covered_joint_indices!=covered or result.summaries!=summaries:raise _Refuse('independent_joint_loss_or_survival_summary_mismatch')
        _check_groups(s,result,states,direct)
        return out(True,'independent_strict_current_joint_source_membership_summary_and_ranked_receipts')
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return out(False,str(ex))


def certified_multi_root_joint_source_sensitivity(binding,world,pin,queries,laws,*,scenarios,policy,method,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),source_budget=JointSourceBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded joint source-sensitivity work required')
    if type(method) is not str or method not in ('reverse','scenario_reverse','scenario_forward','root_scalar'):raise ValueError('explicit joint source sensitivity method required')
    e=_Multi(binding,world,pin,queries,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget);bw=0
    try:
        e.charge();_scenario_input(queries,scenarios,policy,source_budget,e.charge)
        base=e.run_multi('packed');bw=e.engine.work
        if not base.complete:return MultiRootJointSourceCertified(base.status,'strict_unfiltered_current_read:'+base.reason,None,bw,bw,0,0,False)
        s=_JointSource(e,scenarios,policy,source_budget);accept,trans,reverse=s.producer_graph(e.reached);d=_Dag(s)
        outcomes=d.reverse(accept,reverse,method) if method in ('reverse','scenario_reverse') else d.forward_control(accept,trans,method)
        covered,summaries=_summary(s,base,outcomes)
        e.charge(len(d.groups)+len(outcomes));result=MultiRootJointSourceResult(pin,queries,scenarios,policy,base,outcomes,covered,summaries,tuple(d.groups),method,True)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:
        return MultiRootJointSourceCertified('hypothesis' if isinstance(ex,_Stop) else 'ineligible' if isinstance(ex,_Ineligible) else 'refused',str(ex),None,e.engine.work,bw,e.engine.work-bw,0,False)
    v=verify_multi_root_joint_source_sensitivity(binding,world,pin,queries,laws,result,scenarios=scenarios,policy=policy,total_work_units=total_work_units-e.engine.work,budget=budget,catalog_budget=catalog_budget,source_budget=source_budget)
    return MultiRootJointSourceCertified('complete_current_joint_source_sensitivity' if v.ok else 'hypothesis',v.reason,result if v.ok else None,e.engine.work+v.work,bw,e.engine.work-bw,v.work,v.ok)


def selected_joint_source_witness(result,query,target,scenario,*,total_work_units,source_budget=JointSourceBudget()):
    """Structural ordered selected actual current witness; current verifier
    still required for externally supplied/later-epoch receipts.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded joint witness export required')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not MultiRootJointSourceResult or result.complete is not True or type(result.groups) is not tuple or type(result.queries) is not tuple or type(result.scenarios) is not tuple or type(query) is not Query or not _text(target) or type(scenario) is not tuple or not all(_text(x) for x in scenario) or len(result.groups)>source_budget.max_groups:raise _Refuse('invalid_joint_source_witness_request')
        m.charge(len(result.queries)+len(result.scenarios));root=ProductState(query.subject,query.predicate)
        if query not in result.queries or scenario not in result.scenarios:raise _Refuse('unrequested_joint_source_root_or_scenario')
        bit=1<<result.scenarios.index(scenario);found=None
        for i,g in enumerate(result.groups):
            m.charge()
            if type(g) is not SourceWitnessGroup or type(g.scenarios) is not int:raise _Refuse('invalid_joint_source_witness_group')
            if g.state==root and g.object==target and g.scenarios&bit:found=i;break
        if found is None:raise _Refuse('unavailable_under_named_joint_source_exclusion')
        steps=[];i=found
        while i is not None:
            m.charge();g=result.groups[i]
            if not g.scenarios&bit or g.object!=target or len(steps)>source_budget.max_rank:raise _Refuse('invalid_joint_source_witness_chain')
            steps.append(g);j=g.child
            if j is not None and (type(j) is not int or not 0<=j<i):raise _Refuse('invalid_joint_source_witness_rank')
            i=j
        return SelectedJointSourceWitness(query,target,scenario,tuple(steps),m.work,True,'structural_selected_current_receipt_requires_actual_verification')
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return SelectedJointSourceWitness(query,target,scenario,(),m.work,False,str(ex))
