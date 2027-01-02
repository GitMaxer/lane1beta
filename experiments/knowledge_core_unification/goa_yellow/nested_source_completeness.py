"""Independent exact closed exclusion tables for nested source diagnostics.

Does not accept any producer antichain, mask history, witness digest or absence
claim as authority. Recomputes strict current unfiltered catalog qualification,
then independently derives relation endpoint tables from the actual closed
local observation slots and all selected acyclic Laws. All negative statuses
are checked via exact finite closure, and supplied positive proof nodes are
independently replayed against the new current base. No source filtering can
hide an actual unfiltered conflict. No HKB/native support or write authority.
"""
from dataclasses import dataclass

from .law_catalog import CatalogBudget,MAX_WORK
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget,EdgeRef
from .qualified_catalog_read import read_qualified_catalog
from .nested_source_independence import (IndependenceBudget,NestedSourceIndependence,
                                        SourceCandidate,verify_source_witnesses)


@dataclass(frozen=True)
class SourceTableVerification:
    ok:bool
    reason:str
    mode:str
    base_work:int
    table_work:int
    witness_work:int
    candidates_checked:int
    positive_witnesses_checked:int
    relation_states:int
    table_updates:int
    dominated_states:int
    complete_negative_diagnostics:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):return self.base_work+self.table_work+self.witness_work


class _Limit(Exception):pass
class _Invalid(Exception):pass


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit("independent_table_work_limit")
        self.work+=n
    def canonical(self,x,key=None):
        self.charge(len(x)*(1+len(x).bit_length()))
        return tuple(sorted(x,key=key))


def _text(x):return type(x) is str and 0<len(x)<=1024 and bool(x.strip())


class _ClosedSlots:
    """Independent transient index of the *new* strict base, not producer data."""
    def __init__(self,view,laws,budget,meter,exclusions):
        self.b=budget;self.m=meter
        self.rows_by_key={};self.edges={};self.by_head={}
        groups=set();self.fit={}
        for e in view.edges:
            meter.charge()
            if type(e) is not EdgeRef or e.id in self.edges:
                raise _Invalid("invalid_current_edge")
            self.edges[e.id]=e;groups.add(e.source)
            if len(groups)>budget.max_groups:raise _Limit("independent_group_limit")
        referenced=set()
        for s in view.slots:
            meter.charge();key=s.subject,s.predicate
            if key in self.rows_by_key or s.status not in ("observed","missing"):
                raise _Invalid("unfiltered_slot_not_closed")
            group=[]
            for eid in s.edge_ids:
                meter.charge();e=self.edges.get(eid)
                if e is None or eid in referenced or (e.subject,e.predicate)!=key:
                    raise _Invalid("unfiltered_slot_edge_mismatch")
                referenced.add(eid);group.append(e)
            if (s.status=="missing")!= (not group) or (s.functional and len({e.object for e in group})>1):
                raise _Invalid("unfiltered_actual_conflict")
            self.rows_by_key[key]=tuple(group)
        if len(referenced)!=len(self.edges):raise _Invalid("unreferenced_current_edge")
        for law in laws:
            meter.charge();self.by_head.setdefault(law.head,[]).append(law)
            meter.charge(len(law.sources));groups.update(law.sources)
            if len(groups)>budget.max_groups:raise _Limit("independent_group_limit")
        meter.charge(len(exclusions));groups.update(exclusions)
        if len(groups)>budget.max_groups:raise _Limit("independent_group_limit")
        names=meter.canonical(groups)
        self.words=max(1,(len(names)+63)//64)
        meter.charge(len(names)*self.words)
        self.bits={name:1<<i for i,name in enumerate(names)}
        for law in laws:
            z=0
            for source in law.sources:
                meter.charge(self.words);z|=self.bits[source]
            self.fit[law.key]=z
        self.blocked=0
        for g in exclusions:
            meter.charge(self.words);self.blocked|=self.bits[g]
    def rows(self,x,p):
        self.m.charge()
        if (x,p) not in self.rows_by_key:raise _Invalid("unfiltered_required_slot_absent")
        return self.rows_by_key[x,p]


@dataclass(frozen=True)
class _Relation:
    all_values:dict
    conditional_values:dict


class _GeneralTable:
    """Independent witness-free antichain of exact used/fit source-set pairs.

    Derives every grounded typed subrelation from current observations and law
    paths. For child endpoint use, observed and conditional states may dominate
    each other (the parent already supplies a conditional law). Root conditional
    table is preserved separately. Producer witness DAG not consulted.
    """
    def __init__(self,slots,block,pairwise,projection=None):
        self.s=slots;self.m=slots.m;self.b=slots.b;self.words=slots.words
        self.block=block;self.pairwise=pairwise;self.projection=projection;self.memo={};self.active=set()
        self.relations=0;self.updates=0;self.dominated=0
    def admit(self,table,obj,state):
        self.m.charge(1+2*self.words);bucket=table.setdefault(obj,set())
        if state in bucket:self.dominated+=1;return
        l,f=state;remove=[]
        for a,z in bucket:
            self.m.charge(2*self.words)
            if a&l==a and z&f==z:self.dominated+=1;return
            self.m.charge(2*self.words)
            if l&a==l and f&z==f:remove.append((a,z))
        if (len(bucket)-len(remove)>=self.b.max_states_per_bucket
                or self.updates>=self.b.max_states):raise _Limit("independent_general_state_limit")
        self.m.charge(1+len(remove))
        for x in remove:bucket.remove(x)
        self.dominated+=len(remove)
        bucket.add(state);self.updates+=1
    def join(self,a,b):
        l,f=a;u,v=b
        self.m.charge(3*self.words);leaf=l|u;fit=f|v
        if leaf&fit:return None
        if self.pairwise:
            self.m.charge(self.words)
            if l&u:return None
        return leaf,fit
    def resolve(self,x,p):
        self.m.charge();key=x,p
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("recursive_independent_dependency")
        if self.relations>=self.b.max_relation_states:raise _Limit("independent_relation_limit")
        self.active.add(key);self.relations+=1;plain={};derived={}
        for e in self.s.rows(x,p):
            self.m.charge(self.words);mask=self.s.bits[e.source]
            if not mask&self.block:
                if self.projection is not None:
                    self.m.charge(self.words);mask&=self.projection
                self.admit(plain,e.object,(mask,0))
        for law in self.s.by_head.get(p,()):
            self.m.charge(self.words);fit=self.s.fit[law.key]
            if fit&self.block:continue
            if law.guard is None:
                front={};self.admit(front,x,(0,fit))
            else:
                front={}
                for e in self.s.rows(x,law.guard[0]):
                    self.m.charge(2*self.words);mask=self.s.bits[e.source]
                    if e.object==law.guard[1] and not mask&(fit|self.block):
                        if self.projection is not None:
                            self.m.charge(self.words);mask&=self.projection
                        self.admit(front,x,(mask,fit))
            for role in law.path:
                following={}
                for y,previous in front.items():
                    children=self.resolve(y,role).all_values
                    for obj,future in children.items():
                        for a in previous:
                            for b in future:
                                self.m.charge();state=self.join(a,b)
                                if state is not None:self.admit(following,obj,state)
                front=following
                if not front:break
            for obj,states in front.items():
                for state in states:self.admit(derived,obj,state)
        # Exact child relation support: any declared or observed proof suffices.
        # Keep root conditional candidates separate, merge dominance only for
        # subsequent child use. No producer's positive DAG is an input.
        all_values=plain
        for obj,states in derived.items():
            for state in states:self.admit(all_values,obj,state)
        self.active.remove(key)
        result=_Relation(all_values,derived);self.memo[key]=result
        return result


class _FixedTable:
    """Endpoint candidate-bit recurrence, no predecessor/witness state at all."""
    def __init__(self,slots,candidate_groups,common_fit):
        self.s=slots;self.m=slots.m;self.b=slots.b
        self.groups=candidate_groups;self.words=max(1,(len(candidate_groups)+63)//64)
        self.m.charge(len(candidate_groups)*self.words)
        self.bits={g:1<<i for i,g in enumerate(candidate_groups)}
        self.full=(1<<len(candidate_groups))-1
        self.common_fit=common_fit;self.memo={};self.active=set()
        self.relations=0;self.updates=0;self.dominated=0
    def allowed(self,e):
        self.m.charge(self.s.words+2*self.words)
        if e.source in self.common_fit or self.s.bits[e.source]&self.s.blocked:return 0
        return self.full&~self.bits.get(e.source,0)
    def merge(self,table,obj,mask):
        self.m.charge(2*self.words)
        if not mask:return
        old=table.get(obj,0);new=old|mask
        if new==old:self.dominated+=1;return
        if self.updates>=self.b.max_states:raise _Limit("independent_fixed_state_limit")
        self.m.charge();table[obj]=new;self.updates+=1
    def resolve(self,x,p):
        self.m.charge();key=x,p
        if key in self.memo:return self.memo[key]
        if key in self.active:raise _Invalid("recursive_independent_dependency")
        if self.relations>=self.b.max_relation_states:raise _Limit("independent_relation_limit")
        self.active.add(key);self.relations+=1
        all_values={};conditional={}
        for e in self.s.rows(x,p):self.merge(all_values,e.object,self.allowed(e))
        for law in self.s.by_head.get(p,()):
            self.m.charge()
            if law.guard is None:start=self.full
            else:
                start=0
                for e in self.s.rows(x,law.guard[0]):
                    self.m.charge()
                    if e.object==law.guard[1]:
                        self.m.charge(self.words);start|=self.allowed(e)
            front={};self.merge(front,x,start)
            for role in law.path:
                following={}
                for y,mask in front.items():
                    for obj,other in self.resolve(y,role).all_values.items():
                        self.m.charge(self.words);self.merge(following,obj,mask&other)
                front=following
                if not front:break
            for obj,mask in front.items():self.merge(conditional,obj,mask)
        for obj,mask in conditional.items():self.merge(all_values,obj,mask)
        self.active.remove(key)
        result=_Relation(all_values,conditional);self.memo[key]=result
        return result


def _fit_common(laws,m):
    fit=None
    for law in laws:
        m.charge(1+len(law.sources));s=frozenset(law.sources)
        if fit is None:fit=s
        elif s!=fit:return None
    return fit if fit is not None else frozenset()


def _compute(slots,base,laws,mode,pairwise):
    m=slots.m;groups={};head={};q=base.query
    for e in slots.rows(q.subject,q.predicate):
        m.charge();head.setdefault((e.object,e.source),e.id)
        if len(head)>slots.b.max_head_groups:raise _Limit("independent_head_group_limit")
    head_values={x[0] for x in head};m.charge(len(head)+len(base.values))
    unobserved=tuple(v.object for v in base.values if v.object not in head_values)
    fit=_fit_common(laws,m)
    if mode=="auto_tables":mode="fixed_tables" if fit is not None and not pairwise else "general_tables"
    if mode=="auto_projected_tables":
        mode="fixed_tables" if fit is not None and not pairwise else "general_tables" if pairwise else "projected_tables"
    projected=mode in ("projected_tables","projected_scalar_tables")
    if projected and pairwise:raise _Invalid("independent_projection_pairwise_ineligible")
    if mode in ("fixed_tables","fixed_scalar_tables") and (fit is None or pairwise):
        raise _Invalid("independent_fixed_table_ineligible")
    fixed=mode in ("fixed_tables","fixed_scalar_tables")
    scalar=mode in ("scalar_tables","fixed_scalar_tables","projected_scalar_tables")
    out=[];stats=[0,0,0]
    fit_blocked=False
    if fixed:
        for f in fit:
            m.charge(slots.words)
            if slots.bits[f]&slots.blocked:fit_blocked=True
    for (obj,g),eid in head.items():
        m.charge(1+slots.words)
        bit=slots.bits[g]
        if bit&slots.blocked:out.append((obj,g,eid,"excluded_head_group"))
        elif fixed and (g in fit or fit_blocked):out.append((obj,g,eid,"no_independent_derivation"))
        else:groups.setdefault(g,[]).append((obj,eid))
    # Exact logical quotient (ordinary nonpairwise only): a leaf group
    # outside every possible selected fit set, candidate head group, and
    # caller exclusion cannot influence any compatibility constraint.
    fit_projection=0
    if projected:
        for mask in slots.fit.values():
            m.charge(slots.words);fit_projection|=mask
        m.charge(slots.words);fit_projection|=slots.blocked
    def run(gs):
        if fixed:engine=_FixedTable(slots,gs,fit)
        else:
            block=slots.blocked
            if scalar:
                m.charge(slots.words);block|=slots.bits[gs[0]]
            projection=None
            if projected:
                projection=fit_projection
                for g in gs:
                    m.charge(slots.words);projection|=slots.bits[g]
            engine=_GeneralTable(slots,block,pairwise,projection)
        table=engine.resolve(q.subject,q.predicate).conditional_values
        stats[0]+=engine.relations;stats[1]+=engine.updates;stats[2]+=engine.dominated
        return engine,table
    shared=run(tuple(groups)) if groups and not scalar else None
    for g,cases in groups.items():
        engine,table=shared if shared is not None else run((g,))
        for obj,eid in cases:
            if fixed:
                m.charge(engine.words);ok=bool(table.get(obj,0)&engine.bits[g])
            else:
                ok=False;bit=slots.bits[g]
                for leaf,fitmask in table.get(obj,()):
                    m.charge(2*slots.words)
                    if not (leaf|fitmask)&bit:ok=True;break
            out.append((obj,g,eid,"independent_conditional" if ok else "no_independent_derivation"))
    return m.canonical(out,key=lambda a:(a[0],a[1])),unobserved,mode,stats


def verify_source_diagnostic_tables_current(world,query,result,*,binding,catalog,pin,laws,
        total_work_units,caller_exclusions=(),pairwise_distinct_leaves=False,mode="auto_tables",
        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
                max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),shared_prefix=True):
    """External exact completeness qualification independent of producer masks.

    auto_tables selects fixed recurrence only from the actual newly selected
    Law inventory and explicit requested pairwise semantics, never from result
    mode or caller's digest. All work is charged; no partial negative or
    positive qualification on budget/shape exhaustion. This is diagnostic only.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if mode not in ("auto_tables","auto_projected_tables","general_tables","scalar_tables","fixed_tables","fixed_scalar_tables","projected_tables","projected_scalar_tables"):
        raise ValueError("explicit independent table mode required")
    if (type(pairwise_distinct_leaves) is not bool or type(caller_exclusions) is not tuple
            or len(caller_exclusions)>independence_budget.max_groups
            or not all(_text(g) for g in caller_exclusions)
            or len(set(caller_exclusions))!=len(caller_exclusions)):
        raise ValueError("bounded distinct explicit source exclusions required")
    m=_Meter(total_work_units);bw=vw=0;stats=[0,0,0];count=checked=0;actual_mode=mode
    def finish(ok,reason):
        return SourceTableVerification(ok,reason,actual_mode,bw,m.work,vw,count,checked,*stats,ok)
    # Strict receipt shape/intent check before expensive base replay.
    if (type(result) is not NestedSourceIndependence or result.status!="diagnostic_complete"
            or not result.support_complete or result.hkb_support_qualified or result.execution_permitted
            or result.write_permitted or result.caller_exclusions!=caller_exclusions
            or result.pairwise_distinct_leaves is not pairwise_distinct_leaves
            or type(result.candidates) is not tuple or len(result.candidates)>independence_budget.max_head_groups
            or type(result.nodes) is not tuple or len(result.nodes)>independence_budget.max_witness_nodes
            or type(result.unobserved_conditional_values) is not tuple
            or len(result.unobserved_conditional_values)>4096):
        return finish(False,"invalid_external_source_diagnostic")
    base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,shared_prefix=shared_prefix)
    bw=base.work_units;m=_Meter(total_work_units-bw)
    if base.status not in ("fact","conditional_derived") or not base.replay_verified:
        return finish(False,"unfiltered_base:"+base.reason)
    try:
        current=base.read.nested;external=result.base.read.nested
        m.charge(2)
        if (external.owner,external.generation,external.context,external.scope_version,external.query,
            external.selection_digest,external.law_digest)!=(current.owner,current.generation,current.context,
            current.scope_version,current.query,current.selection_digest,current.law_digest):
            raise _Invalid("external_base_pin_mismatch")
        selected=base.read.selection
        m.charge(2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                    for d in selected.declarations)+len(selected.dependency_roles))
        admitted=selected.materialize(binding)
        slots=_ClosedSlots(current.view,admitted,independence_budget,m,caller_exclusions)
        expected,uv,actual_mode,stats=_compute(slots,current,admitted,mode,pairwise_distinct_leaves)
        m.charge(len(result.candidates)+len(expected)+len(result.unobserved_conditional_values))
        supplied=[]
        for c in result.candidates:
            if type(c) is not SourceCandidate:raise _Invalid("malformed_source_candidate")
            supplied.append((c.object,c.head_group,c.head_edge_id,c.status))
        if tuple(supplied)!=expected or result.unobserved_conditional_values!=uv:
            raise _Invalid("independent_closed_exclusion_table_mismatch")
        count=len(expected)
        v=verify_source_witnesses(current.view,admitted,current,result.candidates,result.nodes,
              caller_exclusions,pairwise_distinct_leaves,independence_budget,total_work_units-bw-m.work)
        vw=v.work_units;checked=v.witnesses_checked
        if not v.ok:return finish(False,"witness:"+v.reason)
        return finish(True,"current_closed_source_tables_and_witness_replay")
    except _Limit as e:return finish(False,str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return finish(False,str(e))
