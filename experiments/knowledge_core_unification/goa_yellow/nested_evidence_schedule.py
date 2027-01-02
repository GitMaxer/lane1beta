"""Bounded same-call scheduling of exact nested AND/OR evidence obligations.

External observation requests, never observations/actions. One actual current
same-call independently verified minimal evidence frontier. Each route is OR
over its AND repair multisets. Encode a requirement needing n fresh source
observations as n ordered symbolic prefix atoms (actual requirement shape and
ordinal, NOT a source identity). Union of schedules is max multiplicity per
actual proposition/kind, so shared prerequisites are counted once. Optimize
caller utility per covered route (not per alternative), under a number-of-
external-observations budget. Exact only over emitted current plans, never
availability, fact truth or external action. Fit revalidation required routes
are not immediate conditional utility by default.
"""
from dataclasses import dataclass

from .law_catalog import CatalogBudget,MAX_WORK
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget
from .nested_source_independence import IndependenceBudget
from .nested_evidence_obligations import (Proposition,ObligationBudget,plan_nested_evidence,_pin_ok)


@dataclass(frozen=True,order=True)
class EvidenceTarget:
    object:str
    mode:str
    head_group:str|None
    utility:int=1


@dataclass(frozen=True,order=True)
class _RequirementKey:
    kind:str
    proposition:Proposition


@dataclass(frozen=True)
class ScheduledRequirement:
    kind:str
    proposition:Proposition
    observation_count:int
    current_edge_ids:tuple[str,...]
    epistemic_status:str
    uses:tuple[str,...]
    fresh_groups_mutually_distinct:bool=True
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class CoveredEvidenceRoute:
    target:EvidenceTarget
    alternative_index:int
    requires_fit_revalidation:bool


@dataclass(frozen=True)
class ScheduleBudget:
    max_targets:int=512
    max_alternatives:int=4096
    max_atoms:int=4096
    max_states:int=65536
    max_components:int=512
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative schedule limits required")
        if (self.max_targets>2048 or self.max_alternatives>8192 or self.max_atoms>8192
                or self.max_states>262144 or self.max_components>2048):
            raise ValueError("schedule hard cap")


@dataclass(frozen=True)
class NestedEvidenceSchedule:
    status:str
    reason:str
    method:str
    planner:object
    selected:tuple[ScheduledRequirement,...]
    covered:tuple[CoveredEvidenceRoute,...]
    conditional_utility:int
    observation_count:int
    observation_budget:int
    upper_bound_utility:int
    optimal:bool
    requires_external_fit_revalidation:bool
    revision_required_targets:tuple[EvidenceTarget,...]
    unaffordable_targets:tuple[EvidenceTarget,...]
    non_actionable_targets:tuple[EvidenceTarget,...]
    fresh_groups_distinct_from:tuple[str,...]
    planning_work:int
    schedule_work:int
    final_work:int
    components:int
    search_states:int
    final_current_pin_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    mandatory_atoms_factored:int=0
    factor_splits:int=0
    @property
    def work_units(self):return self.planning_work+self.schedule_work+self.final_work


class _Limit(Exception):pass
class _Invalid(Exception):pass
class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit("schedule_work_limit")
        self.work+=n
    def canonical(self,x,key=None):
        self.charge(len(x)*(1+len(x).bit_length()));return tuple(sorted(x,key=key))


def _text(x):return type(x) is str and 0<len(x)<=1024 and bool(x.strip())


@dataclass(frozen=True)
class _Alternative:
    route_index:int
    alternative_index:int
    mask:int
    revalidation:bool


@dataclass(frozen=True)
class _Target:
    target:EvidenceTarget
    route:object
    alternatives:tuple[_Alternative,...]


def _key(t):return t.object,t.mode,t.head_group


class _Model:
    def __init__(self,planner,targets,include_revalidation,observation_budget,b,m):
        self.b=b;self.m=m;self.cap=observation_budget
        routes={}
        for route in planner.routes:
            m.charge();k=_key(route)
            if k in routes:raise _Invalid("duplicate_current_route")
            routes[k]=route
        if targets is None:
            targets=tuple(EvidenceTarget(r.object,r.mode,r.head_group) for r in planner.routes if r.alternatives)
            m.charge(len(targets))
        if len(targets)>b.max_targets:raise _Limit("schedule_target_limit")
        raw=[];counts={};self.revision=[];self.unaffordable=[];self.non_actionable=[];seen=set()
        self.fresh=None;alternatives=0
        for t in targets:
            m.charge()
            if (type(t) is not EvidenceTarget or not _text(t.object)
                    or t.mode not in ("existing_head_group","new_head_observation")
                    or (t.head_group is not None and not _text(t.head_group))
                    or type(t.utility) is not int or not 1<=t.utility<=1_000_000
                    or _key(t) in seen or _key(t) not in routes):
                raise _Invalid("invalid_or_unknown_schedule_target")
            seen.add(_key(t));r=routes[_key(t)]
            if r.status!="repair_alternatives" or not r.alternatives:
                self.non_actionable.append(t);continue
            if any(p.requires_fit_revalidation for p in r.alternatives):self.revision.append(t)
            options=[]
            for j,p in enumerate(r.alternatives):
                m.charge()
                if p.requires_fit_revalidation and not include_revalidation:continue
                if p.execution_permitted or p.write_permitted or not p.sufficient_only_after_external_verification:
                    raise _Invalid("invalid_plan_authority")
                if p.external_observation_count>observation_budget:continue
                if self.fresh is None:self.fresh=p.fresh_groups_distinct_from
                elif self.fresh!=p.fresh_groups_distinct_from:raise _Invalid("mixed_plan_fresh_source_constraints")
                if not p.fresh_groups_mutually_distinct:raise _Invalid("plan_fresh_source_group_constraints")
                req={}
                for x in p.requirements:
                    m.charge();k=_RequirementKey(x.kind,x.proposition)
                    if k in req or x.execution_permitted or x.write_permitted or not 1<=x.observation_count<=observation_budget:
                        raise _Invalid("invalid_or_duplicate_plan_requirement")
                    req[k]=x.observation_count
                    counts[k]=max(counts.get(k,0),x.observation_count)
                m.charge(len(req))
                if not req or sum(req.values())!=p.external_observation_count:
                    raise _Invalid("plan_observation_count_mismatch")
                options.append((j,req,p.requires_fit_revalidation));alternatives+=1
                if alternatives>b.max_alternatives:raise _Limit("schedule_alternative_limit")
            if not options:
                if all(p.requires_fit_revalidation for p in r.alternatives) and not include_revalidation:continue
                self.unaffordable.append(t);continue
            raw.append((t,r,options))
        self.atoms=[];self.start={}
        for k in m.canonical(counts):
            count=counts[k]
            if len(self.atoms)+count>b.max_atoms:raise _Limit("schedule_atom_limit")
            self.start[k]=len(self.atoms);m.charge(count)
            self.atoms.extend((k,j) for j in range(1,count+1))
        self.words=max(1,(len(self.atoms)+63)//64);self.targets=[]
        for i,(target,route,options) in enumerate(raw):
            masks={}
            for j,req,rv in options:
                mask=0
                for k,n in req.items():
                    m.charge(self.words);mask|=((1<<n)-1)<<self.start[k]
                # Equal requirement masks: prefer no external fit revalidation,
                # then lowest original alternative index. OR utility only once.
                prior=masks.get(mask)
                if prior is None or (rv,j)<(prior.revalidation,prior.alternative_index):
                    masks[mask]=_Alternative(i,j,mask,rv)
            self.targets.append(_Target(target,route,tuple(masks.values())))
        self.upper=sum(t.target.utility for t in self.targets)
        self.states=0;self.mandatory_atoms_factored=0;self.factor_splits=0

    def cost(self,mask):
        self.m.charge(self.words);return mask.bit_count()
    def atom_ids(self,mask):
        out=[]
        while mask:
            self.m.charge(self.words);bit=mask&-mask;out.append(bit.bit_length()-1);mask^=bit
        return tuple(out)
    def better(self,a,b):
        # (gain,cost,mask), deterministic lexicographic atom IDs on ties.
        if a[0]!=b[0]:return a[0]>b[0]
        if a[1]!=b[1]:return a[1]<b[1]
        return self.atom_ids(a[2])<self.atom_ids(b[2])
    def coverage(self,mask,indices):
        gain=0;chosen=[]
        for i in indices:
            t=self.targets[i];best=None
            for alt in t.alternatives:
                self.m.charge(self.words)
                if alt.mask&mask==alt.mask:
                    if best is None or (alt.revalidation,alt.alternative_index)<(best.revalidation,best.alternative_index):
                        best=alt
            if best is not None:
                gain+=t.target.utility;chosen.append(best)
        return gain,tuple(chosen)
    def all_alternatives(self,indices):
        masks=set()
        for i in indices:
            for a in self.targets[i].alternatives:
                self.m.charge();masks.add(a.mask)
        return self.m.canonical(masks)
    def enumerate_unions(self,indices):
        """Exact feasible unions of full AND alternatives; OR route utility."""
        opts=self.all_alternatives(indices);stack=[0];seen={0};front={}
        while stack:
            mask=stack.pop();self.m.charge();self.states+=1
            if self.states>self.b.max_states:raise _Limit("schedule_state_limit")
            cost=self.cost(mask);gain,_=self.coverage(mask,indices)
            prev=front.get(cost)
            if prev is None or self.better((gain,cost,mask),prev):front[cost]=(gain,cost,mask)
            for x in opts:
                self.m.charge(self.words);union=mask|x
                if union in seen:continue
                if self.cost(union)<=self.cap:
                    self.m.charge();seen.add(union);stack.append(union)
                    if len(seen)>self.b.max_states:raise _Limit("schedule_state_limit")
        return self.pareto(front)
    def pareto(self,front):
        out=[];gain=-1
        for cost in self.m.canonical(front):
            self.m.charge();v=front[cost]
            if v[0]>gain:out.append(v);gain=v[0]
        return tuple(out)
    def components(self):
        """Routes joined iff ANY alternatives share an observation atom."""
        parent=list(range(len(self.targets)))
        def find(i):
            while parent[i]!=i:
                self.m.charge();parent[i]=parent[parent[i]];i=parent[i]
            return i
        owner={}
        for i,t in enumerate(self.targets):
            for a in t.alternatives:
                mask=a.mask
                while mask:
                    self.m.charge(self.words);bit=mask&-mask;atom=bit.bit_length()-1;mask^=bit
                    if atom in owner:
                        x=find(i);y=find(owner[atom])
                        if x!=y:parent[y]=x
                    else:owner[atom]=i
        comp={}
        for i in range(len(parent)):
            self.m.charge();comp.setdefault(find(i),[]).append(i)
        if len(comp)>self.b.max_components:raise _Limit("schedule_component_limit")
        return tuple(tuple(v) for v in comp.values())
    def exact(self,components):
        indices=tuple(range(len(self.targets)))
        if not components:
            front=self.enumerate_unions(indices);return front[-1],1 if indices else 0
        comps=self.components()
        merged=((0,0,0),)
        for group in comps:
            front=self.enumerate_unions(group);combined={}
            for gain,cost,mask in merged:
                for g,c,m in front:
                    self.m.charge()
                    if cost+c>self.cap:continue
                    self.m.charge(self.words)
                    v=(gain+g,cost+c,mask|m);prev=combined.get(cost+c)
                    if prev is None or self.better(v,prev):combined[cost+c]=v
            merged=self.pareto(combined)
        return merged[-1],len(comps)
    def residual_components(self,indices,paid):
        """Route connectivity only through still unpaid prerequisite atoms."""
        parent={i:i for i in indices};self.m.charge(len(parent))
        def find(i):
            while parent[i]!=i:
                self.m.charge();parent[i]=parent[parent[i]];i=parent[i]
            return i
        owner={}
        for i in indices:
            for a in self.targets[i].alternatives:
                self.m.charge(self.words);mask=a.mask&~paid
                while mask:
                    self.m.charge(self.words);bit=mask&-mask;atom=bit.bit_length()-1;mask^=bit
                    if atom in owner:
                        x=find(i);y=find(owner[atom])
                        if x!=y:parent[y]=x
                    else:owner[atom]=i
        parts={}
        for i in indices:
            self.m.charge();parts.setdefault(find(i),[]).append(i)
        if len(parts)>self.b.max_components:raise _Limit("schedule_component_limit")
        return tuple(tuple(v) for v in parts.values())

    def residual_union_frontier(self,indices,paid,cap):
        """Exact feasible unpaid mask unions; ancestor prefix already paid."""
        opts=set()
        for i in indices:
            for a in self.targets[i].alternatives:
                self.m.charge(self.words);opts.add(a.mask&~paid)
        opts=self.m.canonical(opts);stack=[0];seen={0};front={}
        while stack:
            mask=stack.pop();self.m.charge();self.states+=1
            if self.states>self.b.max_states:raise _Limit("schedule_state_limit")
            c=self.cost(mask);self.m.charge(self.words)
            gain,_=self.coverage(paid|mask,indices)
            prev=front.get(c)
            if prev is None or self.better((gain,c,mask),prev):front[c]=(gain,c,mask)
            for x in opts:
                self.m.charge(self.words);union=mask|x
                if union in seen:continue
                if self.cost(union)<=cap:
                    self.m.charge();seen.add(union);stack.append(union)
                    if len(seen)>self.b.max_states:raise _Limit("schedule_state_limit")
        return self.pareto(front)

    def merge_residual(self,frontiers,cap):
        merged=((0,0,0),)
        for front in frontiers:
            combined={}
            for gain,cost,mask in merged:
                for g,c,m in front:
                    self.m.charge()
                    if cost+c>cap:continue
                    self.m.charge(2*self.words)
                    if mask&m:raise _Invalid("overlapping_residual_component")
                    v=(gain+g,cost+c,mask|m);prev=combined.get(cost+c)
                    if prev is None or self.better(v,prev):combined[cost+c]=v
            merged=self.pareto(combined)
        return merged

    def factor_component(self,indices,paid,cap,depth=0):
        """Exact optional common purchase plus independently solved residuals.

        Intersection of every *eligible* residual AND alternative is mandatory
        whenever any target in this component is newly covered. Pay the common
        prefix once, recurse over disconnected residual components, and retain
        the no-pay zero-cost option. Empty residual alternatives automatically
        cover their route only in the paid context. Ancestor paid atoms are
        never charged twice.
        """
        self.m.charge()
        if depth>64:raise _Limit("schedule_factor_depth_limit")
        common=None
        for i in indices:
            for a in self.targets[i].alternatives:
                self.m.charge(2*self.words);residual=a.mask&~paid
                common=residual if common is None else common&residual
                if common==0:break
            if common==0:break # no later AND can restore a removed atom
        common=0 if common is None else common
        if common:
            cost=self.cost(common);self.mandatory_atoms_factored+=cost
            # No route in this component can be covered at zero *new* cost:
            # every remaining alternative contains this nonempty common.
            if cost>cap:return ((0,0,0),)
            self.m.charge(self.words);newpaid=paid|common
            groups=self.residual_components(indices,newpaid)
            if len(groups)>1:self.factor_splits+=1
            residual=self.merge_residual((self.factor_component(g,newpaid,cap-cost,depth+1)
                                          for g in groups),cap-cost)
            front={0:(0,0,0)} # explicit no-pay option
            for gain,c,mask in residual:
                self.m.charge(self.words)
                v=(gain,cost+c,common|mask);prior=front.get(cost+c)
                if prior is None or self.better(v,prior):front[cost+c]=v
            return self.pareto(front)
        groups=self.residual_components(indices,paid)
        if len(groups)>1:
            self.factor_splits+=1
            return self.merge_residual((self.factor_component(g,paid,cap,depth+1)
                                        for g in groups),cap)
        return self.residual_union_frontier(indices,paid,cap)

    def factored_exact(self):
        indices=tuple(range(len(self.targets)))
        comps=self.residual_components(indices,0)
        merged=self.merge_residual((self.factor_component(g,0,self.cap) for g in comps),self.cap)
        return merged[-1],len(comps)

    def greedy(self):
        indices=tuple(range(len(self.targets)));opts=self.all_alternatives(indices)
        mask=cost=gain=0;best=(0,0,0)
        while True:
            chosen=None
            for req in opts:
                self.m.charge(self.words);union=mask|req
                if union==mask:continue
                c=self.cost(union)
                if c>self.cap:continue
                g,_=self.coverage(union,indices)
                candidate=(g,c,union)
                if self.better(candidate,best):best=candidate
                if g<=gain:continue
                if chosen is None:chosen=candidate
                else:
                    # exact marginal integer utility / extra observation count
                    a=(g-gain)*(chosen[1]-cost);b=(chosen[0]-gain)*(c-cost)
                    if a>b or (a==b and self.better(candidate,chosen)):chosen=candidate
            if chosen is None:break
            gain,cost,mask=chosen
        return best
    def materialize(self,best):
        gain,cost,mask=best;indices=tuple(range(len(self.targets)))
        # Greedy may retain obsolete alternatives. Replace its union with a
        # complete chosen alternative per covered route; exact optimal unions
        # are already minimal by cost tie. Recheck coverage after reduction.
        while True:
            actual,chosen=self.coverage(mask,indices)
            if actual!=gain:raise _Invalid("schedule_coverage_mismatch")
            compact=0
            for alt in chosen:self.m.charge(self.words);compact|=alt.mask
            if compact==mask:break
            # Strictly decreases a subset of atoms, so finite.
            mask=compact
        counts={};metadata={};routes=[]
        for a in chosen:
            t=self.targets[a.route_index];p=t.route.alternatives[a.alternative_index]
            routes.append(CoveredEvidenceRoute(t.target,a.alternative_index,a.revalidation))
            for r in p.requirements:
                self.m.charge();k=_RequirementKey(r.kind,r.proposition)
                counts[k]=max(counts.get(k,0),r.observation_count)
                old=metadata.get(k)
                if old is None:metadata[k]=(r.current_edge_ids,r.epistemic_status,set(r.uses))
                else:
                    if old[:2]!=(r.current_edge_ids,r.epistemic_status):raise _Invalid("shared_requirement_provenance_mismatch")
                    self.m.charge(len(r.uses));old[2].update(r.uses)
        # Exact prefix multiplicity reconstruction independent of mask result.
        output=[];checkmask=0
        for k in self.m.canonical(counts):
            c=counts[k];ids,status,uses=metadata[k]
            self.m.charge(self.words);checkmask|=((1<<c)-1)<<self.start[k]
            output.append(ScheduledRequirement(k.kind,k.proposition,c,ids,status,self.m.canonical(uses)))
        if checkmask!=compact or sum(counts.values())!=self.cost(compact) or sum(counts.values())>self.cap:
            raise _Invalid("shared_requirement_count_mismatch")
        return tuple(output),tuple(routes),gain,sum(counts.values()),any(r.requires_fit_revalidation for r in routes)


def schedule_nested_evidence(world,query,*,binding,catalog,pin,laws,total_work_units,observation_budget,
        targets=None,include_revalidation=False,method="components",caller_exclusions=(),
        pairwise_distinct_leaves=False,planner_mode="auto",catalog_budget=CatalogBudget(),
        nested_budget=NestedBudget(),verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
                max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),obligation_budget=ObligationBudget(),
        schedule_budget=ScheduleBudget()):
    """Bounded same-call exact plan coverage optimization, not external action."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if type(observation_budget) is not int or not 0<=observation_budget<=8192:
        raise ValueError("bounded external observation count required")
    if type(include_revalidation) is not bool or method not in ("components","factored_components","exact_union","greedy"):
        raise ValueError("explicit scheduling method required")
    if targets is not None and (type(targets) is not tuple or len(targets)>schedule_budget.max_targets):
        raise ValueError("bounded explicit target tuple required")
    if planner_mode=="auto":planner_mode="shared_frontier" if pairwise_distinct_leaves else "projected_shared_frontier"
    planner=plan_nested_evidence(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,independence_budget=independence_budget,
              obligation_budget=obligation_budget,caller_exclusions=caller_exclusions,
              pairwise_distinct_leaves=pairwise_distinct_leaves,mode=planner_mode,verify_frontier=True)
    pw=planner.work_units;sw=fw=component_count=0;model=None;m=None
    def finish(status,reason,selected=(),covered=(),gain=0,cost=0,optimal=False,rv=False,ok=False):
        result=NestedEvidenceSchedule(status,reason,method,planner,selected,covered,gain,cost,observation_budget,
                  gain if optimal else model.upper if model else 0,optimal,rv,
                  tuple(model.revision) if model else (),tuple(model.unaffordable) if model else (),
                  tuple(model.non_actionable) if model else (),model.fresh or () if model else (),
                  pw,sw,fw,component_count,model.states if model else 0,ok,
                  mandatory_atoms_factored=model.mandatory_atoms_factored if model else 0,
                  factor_splits=model.factor_splits if model else 0)
        if result.work_units>total_work_units:raise AssertionError("nested schedule work cap exceeded")
        return result
    if not planner.complete_frontier or planner.status!="obligation_frontier_complete" or not planner.frontier_independently_verified:
        return finish("unqualified","planner:"+planner.reason)
    try:
        # Current proof was internally generated; no externally supplied plan
        # result or prior base can enter this scheduling invocation.
        local=planner.source.diagnostic.base.read.nested
        selected_laws=planner.source.diagnostic.base.read.selection
        fee=12+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                         for d in selected_laws.declarations)+len(selected_laws.dependency_roles)
        if fee>total_work_units-pw:return finish("deferred","final_current_pin_reserve")
        m=_Meter(total_work_units-pw-fee)
        model=_Model(planner,targets,include_revalidation,observation_budget,schedule_budget,m)
        if method=="greedy":best=model.greedy();optimal=False
        elif method=="factored_components":best,component_count=model.factored_exact();optimal=True
        else:best,component_count=model.exact(method=="components");optimal=True
        chosen,covered,gain,cost,rv=model.materialize(best)
        sw=m.work;fw=fee
        if not _pin_ok(binding,catalog,world,pin,query,selected_laws,local):
            return finish("refused","final_current_pin_mismatch")
        status="schedule_complete" if optimal else "greedy_feasible"
        if not model.targets:
            status="revision_required" if model.revision and not include_revalidation else "no_affordable_plan" if model.unaffordable else "no_actionable_plan"
        return finish(status,"bounded_conditional_shared_evidence_union",chosen,covered,gain,cost,optimal,rv,True)
    except _Limit as e:
        if m is not None:sw=m.work
        return finish("deferred",str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if m is not None:sw=m.work
        return finish("refused",str(e))
