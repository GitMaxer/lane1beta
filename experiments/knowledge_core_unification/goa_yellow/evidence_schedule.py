"""Bounded VOI planning over read-only evidence obligations, not execution.

Each value's emitted evidence plan is an AND-set. Completing one observation
may satisfy several plans; visiting more slots is not a quality gain. Choose
an affordable union of whole plans to maximize caller-supplied conditional
utility. An exact finite search certifies optimum ONLY over emitted plans,
not unlisted alternative proofs or actual external observation availability.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key
from heapq import heapify, heappop, heappush
from typing import Mapping

from .evidence_obligations import ObligationResult,MAX_OBLIGATIONS
from .proofs import MAX_WORK

EXTERNAL=frozenset(('head_observation','independent_head_source','premise_alternative','guard_alternative'))
MAX_PLAN_VALUES=512
MAX_STATES=65_536
MAX_COST=10**9


@dataclass(frozen=True)
class EvidenceSchedule:
    status:str
    method:str
    selected:tuple[str,...]
    ordered:tuple[str,...]
    conditionally_completed_values:tuple[str,...]
    conditional_gain:int
    observation_cost:int
    observation_budget:int
    work:int
    upper_bound_gain:int
    optimal:bool
    revision_values:tuple[str,...]
    revision_obligations:tuple[str,...]
    unaffordable_values:tuple[str,...]
    cost_model:str
    component_count:int=0
    largest_component:int=0
    factored_common_count:int=0
    factored_common_cost:int=0
    execution_permitted:bool=False
    write_permitted:bool=False


class _Exhausted(Exception):pass
class _StateBound(Exception):pass
class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Exhausted
        self.work+=n


def schedule_evidence(result:ObligationResult,*,observation_budget:int,work_budget:int,
                      costs:Mapping[str,int]|None=None,
                      utilities:Mapping[str,int]|None=None,method:str='exact')->EvidenceSchedule:
    """Propose external evidence verification order under explicit budgets.

    Default cost is one unit per distinct external observation (not measured
    energy/time). Default utility is one per conditionally supported value;
    supplied integer costs/utilities are caller estimates, not invented
    probabilities. Source-dependency order is respected, and no law needing
    revalidation is counted as an immediately completed support plan.
    """
    if not isinstance(result,ObligationResult):raise ValueError('obligation result required')
    if type(observation_budget) is not int or not 0<=observation_budget<=MAX_COST:raise ValueError('observation cap')
    if type(work_budget) is not int or not 0<=work_budget<=MAX_WORK:raise ValueError('search cap')
    if method not in ('exact','greedy','components','factored_components'):raise ValueError('unknown evidence scheduling method')
    cost_model='unit_observation_count' if costs is None else 'caller_supplied_integer_cost'
    meter=_Meter(work_budget)
    bestmask=0;bestgain=0;bestcost=0;bestvalues=();ids=();table={};receipt_position={};weights=();plans=[];words=1
    revision=();unaffordable=();revision_obligations=tuple(o.id for o in result.obligations if o.kind in ('law_revalidation','resolve_conflict','review_competing_proofs','reacquire_current_view'))
    upper=len(result.plans)*(1 if utilities is None else MAX_COST)
    component_count=largest_component=factored_common_count=factored_common_cost=0

    def selected(mask):return tuple(ids[i] for i in range(len(ids)) if mask>>i&1)
    def finish(status,optimal=False,ordered=()):
        return EvidenceSchedule(status,method,selected(bestmask),ordered,bestvalues,bestgain,bestcost,
                                observation_budget,meter.work,bestgain if optimal else upper,optimal,
                                revision,revision_obligations,unaffordable,cost_model,component_count,largest_component,factored_common_count,factored_common_cost)
    if not result.complete:return finish('incomplete_obligation_set')
    if len(result.obligations)>MAX_OBLIGATIONS or len(result.plans)>MAX_PLAN_VALUES:
        return finish('obligation_shape_bound')
    if result.status=='revision_required' and not result.plans:
        return finish('revision_required')
    if result.status in ('unknown','no_obligation') and not result.plans:
        return finish(result.status,True)
    try:
        for i,o in enumerate(result.obligations):
            meter.charge()
            if o.id in table or o.execution_permitted or o.write_permitted:
                raise ValueError('invalid obligation authority or duplicate')
            table[o.id]=o;receipt_position[o.id]=i
        revision=tuple(sorted(p.object for p in result.plans if p.requires_law_revalidation))
        eligible=[];seen=set();used=set();stamp=None
        for p in result.plans:
            meter.charge(1+len(p.obligations))
            if p.object in seen:raise ValueError('duplicate value plan')
            seen.add(p.object)
            if p.requires_law_revalidation:continue
            if not p.sufficient_under_current_law_declarations or p.execution_permitted:continue
            required=frozenset(p.obligations)
            if len(required)!=p.external_observation_count or not required:
                raise ValueError('invalid emitted observation plan')
            for ident in required:
                o=table.get(ident)
                if o is None or o.kind not in EXTERNAL or not set(o.depends_on)<=required or not set(o.exclude_sources_from)<=set(o.depends_on):
                    raise ValueError('missing or nonexternal dependency')
                meter.charge(len(o.depends_on))
                if any(receipt_position[d]>=receipt_position[ident] for d in o.depends_on):
                    raise ValueError('cyclic or non-topological obligation receipt')
                actual_stamp=(o.owner,o.generation,o.context,o.scope_version)
                if stamp is None:stamp=actual_stamp
                elif actual_stamp!=stamp:raise ValueError('mixed evidence scope or generation')
            value=1 if utilities is None else utilities.get(p.object)
            if type(value) is not int or not 1<=value<=MAX_COST:raise ValueError('positive utility required')
            eligible.append((p.object,required,value));used.update(required)
        ids=tuple(sorted(used));positions={x:i for i,x in enumerate(ids)};words=max(1,(len(ids)+63)//64)
        weighted=[]
        for ident in ids:
            meter.charge();c=1 if costs is None else costs.get(ident)
            if type(c) is not int or not 1<=c<=MAX_COST:raise ValueError('positive observation cost required')
            weighted.append(c)
        weights=tuple(weighted)
        def cost(mask):
            total=0
            while mask:
                meter.charge();bit=mask&-mask;total+=weights[bit.bit_length()-1];mask^=bit
            return total
        unaff=[]
        for obj,req,value in eligible:
            meter.charge(len(req));mask=sum(1<<positions[x] for x in req)
            c=cost(mask)
            if c>observation_budget:unaff.append(obj)
            else:plans.append((obj,mask,value))
        plans.sort();unaffordable=tuple(sorted(unaff));upper=sum(p[2] for p in plans)
        if not plans:return finish('no_affordable_immediate_plan',method!='greedy')

        def coverage(mask):
            gain=0;data=[]
            for obj,req,utility in plans:
                meter.charge(words)
                if req&mask==req:gain+=utility;data.append(obj)
            return gain,tuple(data)
        def improve(mask,c,gain,values):
            nonlocal bestmask,bestcost,bestgain,bestvalues
            if (gain>bestgain or (gain==bestgain and (c<bestcost or
                 (c==bestcost and selected(mask)<selected(bestmask))))):
                bestmask=mask;bestcost=c;bestgain=gain;bestvalues=values

        def greedy_seed():
            mask=0;c=0;gain=0;vals=()
            while True:
                options=[];unions=set()
                for _,req,_ in plans:
                    meter.charge(words);missing=req&~mask
                    if not missing:continue
                    union=mask|req
                    if union in unions:continue
                    unions.add(union);extra=cost(missing)
                    if c+extra>observation_budget:continue
                    g,v=coverage(union)
                    improve(union,c+extra,g,v)
                    options.append((union,extra,g,v))
                if not options:break
                # Exact integer ratio comparison avoids floating tie errors.
                def cmp(a,b):
                    aa=(a[2]-gain)*b[1];bb=(b[2]-gain)*a[1]
                    return -1 if aa>bb else 1 if aa<bb else -1 if (a[1],a[0])<(b[1],b[0]) else 1 if (a[1],a[0])>(b[1],b[0]) else 0
                union,extra,g,v=min(options,key=cmp_to_key(cmp))
                mask=union;c+=extra;gain=g;vals=v
                improve(mask,c,gain,vals)
            return mask,c
        def global_exact():
            # Enumerating unions of complete plans is sufficient: remove
            # observations not needed by a completed plan, without reducing
            # utility. The feasible-single-plan upper bound overcounts overlap.
            stack=[(0,0)];visited={0}
            while stack:
                meter.charge();mask,c=stack.pop();gain,vals=coverage(mask);improve(mask,c,gain,vals)
                expansions=[];possible=gain
                for _,req,utility in plans:
                    meter.charge(words);missing=req&~mask
                    if not missing:continue
                    extra=cost(missing)
                    if c+extra>observation_budget:continue
                    possible+=utility
                    union=mask|req
                    if union not in visited:expansions.append((union,c+extra))
                if possible<bestgain or (possible==bestgain and c>=bestcost):continue
                for union,newcost in sorted(set(expansions),key=lambda p:(-p[1],-p[0])):
                    meter.charge()
                    if union in visited:continue
                    if len(visited)>=MAX_STATES:raise _StateBound
                    visited.add(union);stack.append((union,newcost))

        def component_exact(factor=False):
            nonlocal component_count,largest_component,factored_common_count,factored_common_cost
            # A common obligation alone proves the overlap graph connected;
            # skip union-find in that common negative regime. Otherwise find
            # exact components on shared obligation bits. Different components
            # have disjoint observation sets, so utility and cost are additive.
            common=plans[0][1]
            for _,req,_ in plans[1:]:
                meter.charge(words);common&=req
                if not common:break
            if common and not factor:
                component_count=1;largest_component=len(plans);global_exact();return
            # Exact mandatory-core conditioning: every nonempty plan union
            # pays the common mask once. Remove it from residual requirements,
            # then decompose only truly disjoint residual obligations. Plans
            # with empty residual are already completed by the fixed core.
            fixed_mask=common if factor else 0
            fixed_cost=cost(fixed_mask) if fixed_mask else 0
            factored_common_count=fixed_mask.bit_count();factored_common_cost=fixed_cost
            fixed_gain=0;fixed_values=[];residual=plans
            if fixed_mask:
                residual=[]
                for obj,req,value in plans:
                    meter.charge(words);need=req&~fixed_mask
                    if not need:fixed_gain+=value;fixed_values.append(obj)
                    else:residual.append((obj,need,value))
                improve(fixed_mask,fixed_cost,fixed_gain,tuple(fixed_values))
            if not residual:
                component_count=0;largest_component=0;return
            parent=list(range(len(residual)));rank=[0]*len(residual);first={}
            def find(x):
                while parent[x]!=x:
                    meter.charge();parent[x]=parent[parent[x]];x=parent[x]
                return x
            def unite(a,b):
                a,b=find(a),find(b);meter.charge()
                if a==b:return
                if rank[a]<rank[b]:a,b=b,a
                parent[b]=a
                if rank[a]==rank[b]:rank[a]+=1
            for i,(_,mask,_) in enumerate(residual):
                while mask:
                    meter.charge();bit=mask&-mask;mask^=bit
                    if bit in first:unite(i,first[bit])
                    else:first[bit]=i
            groups={}
            for i,p in enumerate(residual):meter.charge();groups.setdefault(find(i),[]).append(p)
            components=tuple(sorted(groups.values(),key=lambda g:g[0][0]))
            component_count=len(components);largest_component=max(map(len,components))
            if component_count==1:
                global_exact();return

            def consider(frontier,c,gain,mask,values):
                old=frontier.get(c)
                if old is None or gain>old[0] or gain==old[0] and selected(mask)<selected(old[1]):
                    frontier[c]=(gain,mask,values)

            def pareto(frontier):
                out={};high=-1
                for c,(g,m,v) in sorted(frontier.items()):
                    meter.charge()
                    if g>high:out[c]=(g,m,v);high=g
                return out

            combined={fixed_cost:(fixed_gain,fixed_mask,tuple(fixed_values))};state_total=1
            for group in components:
                # Local exact union frontier; no global utility pruning here,
                # since lower-cost local tradeoffs may be globally useful.
                local={};stack=[(0,0)];visited={0}
                while stack:
                    meter.charge();mask,c=stack.pop();gain=0;values=[];expansions=[]
                    for obj,req,value in group:
                        meter.charge(words);missing=req&~mask
                        if not missing:gain+=value;values.append(obj);continue
                        extra=cost(missing)
                        if c+extra<=observation_budget-fixed_cost:
                            union=mask|req
                            if union not in visited:expansions.append((union,c+extra))
                    consider(local,c,gain,mask,tuple(values))
                    for union,newcost in sorted(set(expansions),key=lambda p:(-p[1],-p[0])):
                        meter.charge()
                        if union in visited:continue
                        state_total+=1
                        if state_total>MAX_STATES:raise _StateBound
                        visited.add(union);stack.append((union,newcost))
                local=pareto(local);nxt={}
                for ca,(ga,ma,va) in sorted(combined.items()):
                    for cb,(gb,mb,vb) in sorted(local.items()):
                        meter.charge()
                        if ca+cb>observation_budget:continue
                        meter.charge(words);mask=ma|mb;gain=ga+gb;values=tuple(sorted((*va,*vb)))
                        consider(nxt,ca+cb,gain,mask,values)
                        improve(mask,ca+cb,gain,values)
                        if len(nxt)>MAX_STATES:raise _StateBound
                combined=pareto(nxt)

        # Reserve a provable upper bound for final topological ordering before
        # spending search work. A bounded search can then return a feasible,
        # fully ordered incumbent without claiming optimality. The bound is
        # shared by greedy and exact, so neither gets free output work.
        max_n=min(len(ids),observation_budget//min(weights))
        max_dep=max((len(table[x].depends_on) for x in ids),default=0)
        reserve=2*max_n*(1+max_dep)
        if meter.work>work_budget-reserve:return finish('work_or_state_bound')
        meter.cap=work_budget-reserve
        optimal=False;bounded=False
        try:
            greedy_seed()
            if method=='exact':global_exact();optimal=True
            elif method=='components':component_exact();optimal=True
            elif method=='factored_components':component_exact(factor=True);optimal=True
        except (_Exhausted,_StateBound):bounded=True
        meter.cap=work_budget
        # Linear dependency traversal using a deterministic ready heap. The
        # reserved 2*nodes+2*edges logical units cover this exact order.
        chosen=set(selected(bestmask));indegree={};dependents={}
        for ident in sorted(chosen):
            o=table[ident];meter.charge(1+len(o.depends_on))
            if not set(o.depends_on)<=chosen:raise ValueError('missing selected dependency')
            indegree[ident]=len(o.depends_on)
            for pred in o.depends_on:dependents.setdefault(pred,[]).append(ident)
        ready=[ident for ident,d in indegree.items() if not d];heapify(ready);ordered=[]
        while ready:
            ident=heappop(ready);meter.charge();ordered.append(ident)
            for child in dependents.get(ident,()):
                meter.charge();indegree[child]-=1
                if indegree[child]==0:heappush(ready,child)
        if len(ordered)!=len(chosen):raise ValueError('cyclic source dependency')
        if bounded:
            return finish('bounded_incumbent' if ordered else 'work_or_state_bound',False,tuple(ordered))
        return finish('exact_optimal' if optimal else 'greedy_complete',optimal,tuple(ordered))
    except (_Exhausted,_StateBound):
        # Incumbent is conditional and may lack a complete dependency order.
        # Do not advertise optimality or an actionable execution schedule.
        return finish('work_or_state_bound')
