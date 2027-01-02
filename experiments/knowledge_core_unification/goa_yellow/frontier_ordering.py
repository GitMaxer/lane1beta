"""Experimental ordered, query-local HKB slot acquisition.

Only reachable states of declared typed paths/verified guards enter the
pending menu. Every slot lookup is current and all-or-nothing. The extractor
never claims semantic truth. It emits a PlannedExtraction for independent
current-slot and path-closure verification followed by the normal proof.
Learned ordering is an optional numeric pairwise regret table; no facts,
answers, graph payloads or entity IDs are retained in the table.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from types import MappingProxyType
from random import Random

try:
    from .extraction import (ExtractionBudget,ExtractionCost,GraphView,SlotEvidence,SeedHit,
                            StaleSnapshot,_Meter,_edge,_slot_status)
    from .path_extraction import PathPlan,PlanLimits,PlanCost,PlannedExtraction
except ImportError:
    from frontier_snapshot.extraction import (ExtractionBudget,ExtractionCost,GraphView,SlotEvidence,SeedHit,
                            StaleSnapshot,_Meter,_edge,_slot_status)
    from frontier_snapshot.path_extraction import PathPlan,PlanLimits,PlanCost,PlannedExtraction


@dataclass(frozen=True)
class Consumer:
    law:int
    phase:int # -1 guard; nonnegative ordered body position
    subject:str


@dataclass(frozen=True)
class Candidate:
    key:tuple[str,str]
    guard:bool
    functional:bool
    remaining_hops:int
    deepest:int
    waiters:int
    pending:int
    edges:int
    remaining_work:int
    def relative(self,base):
        # No subject/predicate identities or unseen slot size in keys.
        cap=0 if self.remaining_work<32 else 1 if self.remaining_work<96 else 2 if self.remaining_work<256 else 3
        pending=0 if self.pending<=2 else 1 if self.pending<=5 else 2
        share=0 if self.waiters<base.waiters else 1 if self.waiters==base.waiters else 2
        return (
            (1,int(self.guard),int(base.guard),int(self.functional),int(base.functional),
             min(4,self.remaining_hops),min(4,base.remaining_hops),share,pending,cap),
            (0,int(self.guard),int(base.guard),int(self.functional),int(base.functional),share,cap),
        )


@dataclass(frozen=True)
class Pair:
    group:str
    candidate:Candidate
    baseline:Candidate
    quality_delta:float
    utility_delta:float


@dataclass(frozen=True)
class Bucket:
    key:tuple
    mean:float|None
    safe:float|None


@dataclass(frozen=True)
class SlotTable:
    buckets:tuple[Bucket,...]
    supported:int
    positive_mean:int
    positive_safe:int
    lookup:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        object.__setattr__(self,"lookup",MappingProxyType({b.key:b for b in self.buckets}))
    @classmethod
    def fit(cls,rows,min_rows=6,min_groups=3,min_gain=.005):
        grouped={}
        for r in rows:
            for k in r.candidate.relative(r.baseline):
                grouped.setdefault(k,{}).setdefault(r.group,[]).append(r)
        buckets=[];supported=pm=ps=0
        for k,groups in grouped.items():
            if len(groups)<min_groups or sum(map(len,groups.values()))<min_rows:continue
            supported+=1
            q=[sum(r.quality_delta for r in rs)/len(rs)for rs in groups.values()]
            u=[sum(r.utility_delta for r in rs)/len(rs)for rs in groups.values()]
            mean=sum(u)/len(u)if sum(q)/len(q)>=-1e-12 and sum(u)/len(u)>=min_gain else None
            safe=min(u)if min(q)>=-1e-12 and min(u)>=min_gain and all(r.quality_delta>=-1e-12 for rs in groups.values()for r in rs)else None
            pm+=mean is not None;ps+=safe is not None
            if mean is not None or safe is not None:buckets.append(Bucket(k,mean,safe))
        return cls(tuple(sorted(buckets,key=lambda b:b.key)),supported,pm,ps)
    def active(self,robust):
        return bool(self.positive_safe if robust else self.positive_mean)
    def estimate(self,candidate,baseline,robust):
        for k in candidate.relative(baseline):
            b=self.lookup.get(k)
            if b is not None:
                val=b.safe if robust else b.mean
                if val is not None:return val,k
        return None,None
    def filtered(self,allowed):
        return SlotTable(tuple(Bucket(b.key,b.mean,b.safe if b.key in allowed else None)for b in self.buckets),
                         self.supported,self.positive_mean,sum(b.safe is not None and b.key in allowed for b in self.buckets))


def calibrate(table,rows):
    proposed={}
    for r in rows:
        val,k=table.estimate(r.candidate,r.baseline,True)
        if val is not None:proposed.setdefault(k,[]).append(r)
    return frozenset(k for k,rs in proposed.items()if len(rs)>=4 and len({r.group for r in rs})>=2 and
                     all(r.quality_delta>=-1e-12 for r in rs) and sum(r.utility_delta for r in rs)>0)


def structural_order(candidates):
    # Strong fixed policy: guard before body, shared consumers, functional
    # closure, then shortest remaining path; canonical key is final tie.
    return tuple(sorted(candidates,key=lambda c:(-int(c.guard),-c.waiters,-int(c.functional),c.remaining_hops,-c.deepest,c.key)))


def depth_order(candidates):
    return tuple(sorted(candidates,key=lambda c:(-c.deepest,c.remaining_hops,-int(c.guard),c.key)))


def breadth_order(candidates):
    return tuple(sorted(candidates,key=lambda c:(c.deepest,-int(c.guard),-c.waiters,c.key)))


@dataclass(frozen=True)
class DecisionTrace:
    candidates:tuple[Candidate,...]
    structural:tuple[str,str]
    chosen:tuple[str,str]
    work_before:int
    model_fee:int


@dataclass(frozen=True)
class FrontierExtraction:
    planned:PlannedExtraction
    selection_work:int
    feature_work:int
    trace:tuple[DecisionTrace,...]
    switched:int
    forced_applied:bool
    failed_slots:int
    @property
    def work_units(self):
        return self.planned.work_units+self.selection_work+self.feature_work


def extract_ordered_view(world,plan:PathPlan,budget:ExtractionBudget,*,owner:str,policy:str="structural",
                         table:SlotTable|None=None,robust:bool=False,random_seed:int=0,
                         forced_prefix:tuple[tuple[str,str],...]=(),forced_fee_index:int|None=None,
                         limits:PlanLimits=PlanLimits(max_states=4096),
                         early_conflict:bool=True)->FrontierExtraction:
    """One bounded shared acquisition meter, one immutable query-local view.

    Forced prefixes are experimental FIT/CAL counterfactuals only. They
    must select an actual admitted pending key; arbitrary requests fail
    closed. Independent path-plan verification remains a separate caller
    action before any positive proof can be used.
    """
    if not isinstance(plan,PathPlan)or not isinstance(budget,ExtractionBudget):raise ValueError("typed plan/budget required")
    if policy not in{"structural","depth","breadth","random","learned"}:raise ValueError("unknown ordering")
    scope=world.scope_versions.get(plan.context,"")
    if world.version!=plan.generation or owner!=plan.owner or(plan.expected_scope_version is not None and plan.expected_scope_version!=scope):
        raise StaleSnapshot("owner/generation/scope mismatch")
    ek=tuple(vars(ExtractionCost()));pk=tuple(vars(PlanCost()))
    counters={k:0 for k in ek+pk+("selection","features")}
    meter=_Meter(budget,counters);reasons=set();halt=False;decisive=False
    roles=plan.roles;depth=max((len(p.chain)for p in plan.paths),default=1)
    schema={};slots={};groups={};edges=[];nodes=set();seeds=()
    active=set();inactive=set();conflicts=set();pending={};seen=set();failed=set()
    trace=[];switched=0;forced_applied=False;cache_hits=0;rng=Random(random_seed)

    def pay(key,n=1,*,stop=True):
        nonlocal halt
        if meter.charge(key,n):return True
        reasons.add("work_budget")
        if stop:halt=True
        return False

    def finish():
        if world.version!=plan.generation or world.scope_versions.get(plan.context,"")!=scope:
            raise StaleSnapshot("snapshot changed")
        counters["accepted_edges"]=len(edges);counters["accepted_nodes"]=len(nodes)
        ec=ExtractionCost(**{k:counters[k]for k in ek});pc=PlanCost(**{k:counters[k]for k in pk})
        complete=decisive or(not reasons and not pending and not halt)
        status="head_conflict"if decisive else"plan_closed"if complete else"+".join(sorted(reasons))or"incomplete"
        view=GraphView(owner,world.version,plan.context,scope,tuple(edges),tuple(slots.values()),False,
                       "ordered_frontier+"+status,seeds,roles,depth,ec,False)
        planned=PlannedExtraction(view,plan.digest,complete,status,
                tuple(p.id for p in plan.paths if p.id in active),tuple(p.id for p in plan.paths if p.id in inactive),
                (),tuple(sorted(conflicts)),pc,0,cache_hits)
        out=FrontierExtraction(planned,counters["selection"],counters["features"],tuple(trace),switched,forced_applied,len(failed))
        if out.work_units!=meter.used:raise AssertionError("frontier accounting mismatch")
        return out

    if len(plan.paths)>limits.max_paths or depth>limits.max_path_length or len(roles)>budget.max_roles:
        reasons.add("plan_shape_budget");return finish()
    declarations=1+sum(1+len(p.chain)+(2 if p.guard else 0)for p in plan.paths)
    if not pay("declaration_checks",declarations):return finish()
    for p in plan.paths:
        for context,pin in p.fit_versions:
            if not pay("pin_checks"):return finish()
            if world.scope_versions.get(context)!=pin:reasons.add("stale_path_law");return finish()
    for role in roles:
        if not pay("schema_reads"):return finish()
        schema[role]=world.schema.get(role)
        if schema[role]is None:reasons.add("unknown_role");return finish()
    if budget.max_seeds<1 or budget.max_nodes<1 or not pay("seed_checks")or world.entities.get(plan.subject)is None:
        reasons.add("seed_budget_or_unknown");return finish()
    seeds=(SeedHit(plan.subject,None,None),);nodes.add(plan.subject)

    def read_slot(key):
        nonlocal halt
        subject,predicate=key
        if subject not in nodes or predicate not in schema:raise AssertionError("non-admitted target")
        if counters["role_checks"]>=budget.max_role_checks or not pay("role_checks"):
            reasons.add("role_check_budget");return None
        role=schema[predicate]
        if world.entities.get(subject)!=role.domain:
            reasons.add("ill_typed_path");failed.add(key);return None
        if counters["lookups"]>=budget.max_lookups or len(slots)>=budget.max_lookups+1 or not pay("lookups"):
            reasons.add("lookup_budget");return None
        rows=world.lookup(plan.context,subject,predicate)
        if type(rows)is not tuple:raise ValueError("immutable current rows required")
        n=len(rows)
        if n>min(budget.max_rows-counters["rows_inspected"],budget.max_edges-len(edges)):
            reasons.add("row_or_edge_budget");counters["rows_skipped_before_inspection"]+=n;failed.add(key);return None
        if not meter.can(n):
            reasons.add("work_budget");counters["rows_skipped_before_inspection"]+=n;failed.add(key);return None
        refs=[]
        for row in rows:
            pay("rows_inspected")
            e=_edge(world,row,subject,predicate,plan.context,scope,role)
            if refs and refs[-1].id>=e.id:raise ValueError("noncanonical observation")
            refs.append(e)
        new={e.object for e in refs}-nodes
        if len(nodes)+len(new)>budget.max_nodes:
            reasons.add("node_budget");failed.add(key);return None
        status=_slot_status(refs,role.functional)
        slot=SlotEvidence(subject,predicate,role.functional,status,tuple(e.id for e in refs))
        slots[key]=slot;groups[key]=tuple(refs);edges.extend(refs);nodes.update(new)
        if status=="conflict":conflicts.add(key)
        return slot

    head=read_slot((plan.subject,plan.head))
    if head is None:return finish()
    if head.status=="conflict":decisive=True;return finish()

    def register(c):
        nonlocal cache_hits,halt
        if halt:return
        if c in seen:return
        if counters["state_steps"]>=limits.max_states or not pay("state_steps"):
            reasons.add("state_budget");halt=True;return
        seen.add(c)
        p=plan.paths[c.law]
        if c.phase>=len(p.chain):return
        key=(c.subject,p.guard[0]if c.phase==-1 else p.chain[c.phase])
        if not pay("cache_checks"):return
        if key in slots:
            cache_hits+=1;consume(c,key)
        elif key not in failed:pending.setdefault(key,[]).append(c)

    def consume(c,key):
        nonlocal halt
        if halt:return
        p=plan.paths[c.law];slot=slots[key];refs=groups[key]
        if c.phase==-1:
            if not pay("guard_checks",1+len(refs)):return
            if slot.status!="observed"or not any(e.object==p.guard[1]for e in refs):
                inactive.add(p.id)
                if slot.status=="conflict"and early_conflict:reasons.add("observed_conflict_stop");halt=True
                return
            active.add(p.id);register(Consumer(c.law,0,plan.subject));return
        if slot.status=="conflict"and early_conflict:
            reasons.add("observed_conflict_stop");halt=True;return
        if slot.status!="observed"or c.phase+1>=len(p.chain):return
        if not pay("transition_edges",len(refs)):return
        for e in refs:
            register(Consumer(c.law,c.phase+1,e.object))
            if halt:return

    for i,p in enumerate(plan.paths):
        if halt:break
        if p.guard:register(Consumer(i,-1,plan.subject))
        else:active.add(p.id);register(Consumer(i,0,plan.subject))

    while pending and not halt:
        # Meter all candidate metadata scans before policy choice. No HKB
        # row lookup or degree prefetch is used for scheduling.
        values=[]
        rem=budget.max_work_units-meter.used
        for key,cs in pending.items():
            if not pay("selection",2+len(cs)):break
            values.append(Candidate(key,any(c.phase==-1 for c in cs),schema[key[1]].functional,
                    min(len(plan.paths[c.law].chain)-max(0,c.phase)for c in cs),
                    max(c.phase for c in cs),len(cs),len(pending),len(edges),rem))
        if halt:break
        if not pay("selection",len(values)*max(1,len(values).bit_length())):break
        ranked=structural_order(values);base=ranked[0];choice=base;fee=0
        # These controls perform an additional deterministic ordering beyond
        # the shared structural trace. Charge its bounded sort estimate too;
        # never grant a free static preprocessing advantage.
        if policy in {"depth","breadth","random"}:
            if not pay("selection",len(values)*max(1,len(values).bit_length())):break
            if policy=="depth":choice=depth_order(values)[0]
            elif policy=="breadth":choice=breadth_order(values)[0]
            else:choice=rng.choice(tuple(sorted(values,key=lambda c:c.key)))
        alternatives=ranked[1:4]
        idx=len(trace)
        forced=idx<len(forced_prefix)
        # Actual learned table touches at most 2 keys for each of <=3
        # alternatives. Fixed fee in forced counterfactual applies only to
        # the intervention step, never changes earlier replay state.
        if (policy=="learned"and table is not None and table.active(robust)and alternatives)or forced_fee_index==idx:
            fee=1+2*len(alternatives)
            if not pay("features",fee):break
            if policy=="learned"and not forced:
                scored=[]
                for c in alternatives:
                    value,_=table.estimate(c,base,robust)
                    if value is not None:scored.append((value,c))
                if scored:choice=max(scored,key=lambda pair:(pair[0],pair[1].key))[1]
        if forced:
            wanted=forced_prefix[idx]
            found=next((c for c in values if c.key==wanted),None)
            if found is None:
                reasons.add("forced_unadmitted_target");halt=True;break
            choice=found
            if idx==forced_fee_index:forced_applied=True
        if choice.key!=base.key:switched+=1
        trace.append(DecisionTrace(tuple(ranked),base.key,choice.key,meter.used,fee))
        consumers=pending.pop(choice.key)
        slot=read_slot(choice.key)
        if slot is None:
            failed.add(choice.key)
            continue
        for c in consumers:
            consume(c,choice.key)
            if halt:break
    return finish()
