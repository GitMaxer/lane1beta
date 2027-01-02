"""Bounded multi-goal strict right-regular singleton (optional explicit pair)
proposal overlays. Not full minimal completion families or possible worlds.

Actual current complete closure is verified once. Every requested singleton
and explicitly requested distinct-slot pair is evaluated exactly. A packed
scenario-state frontier shares actual typed slot/guard/prefix reads while a
separate per-overlay literal closure independently verifies every scenario.
Membership mode is an exact finite hypothetical result, not a proof witness;
explicit witness mode separately produces and replays ordered actual/proposal
witnesses for newly available goals and reached/touched conflicts. No writes.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from .proofs import Query,Receipt,MAX_WORK
from .law_catalog import CatalogBudget,CatalogPin
from .regular_recursive import ProductState,regular_recursive,verify_regular
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .regular_hypothetical import (Proposal,HypotheticalBudget,HypotheticalHop,HypotheticalStep,
    _Meter,_Slots,_Conflict,_name,_validate,_by,_verify_witness)
from .hypothetical_conflicts import ConflictWitness,ConflictValue,_witness,_replay_witness

@dataclass(frozen=True)
class GoalOverlayWitness:
    target:str
    used_proposal_ids:tuple[str,...]
    path:tuple[HypotheticalStep,...]
    epistemic_status:str='conditional_under_explicit_hypothetical_overlay_only'
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class GoalOverlayOutcome:
    proposal_ids:tuple[str,...]
    status:str # compatible_overlay | conflicting_overlay
    goals:tuple[tuple[str,str],...] # current already present / hypothetical availability / unavailable
    witnesses:tuple[GoalOverlayWitness,...]=()
    conflict_witness:ConflictWitness|None=None
    conflict_used_proposal_ids:tuple[str,...]=()
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class SingletonSlotRange:
    subject:str
    predicate:str
    alternative_count:int
    compatible_count:int
    conflicting_count:int
    min_new_goals_valid:int|None
    max_new_goals_valid:int|None
    common_new_goals_valid:tuple[str,...]
    possible_new_goals_valid:tuple[str,...]

@dataclass(frozen=True)
class GoalOverlayResult:
    status:str
    reason:str
    pin:CatalogPin
    query:Query
    targets:tuple[str,...]
    proposals:tuple[Proposal,...]
    pairs:tuple[tuple[str,str],...]
    current_goals:tuple[tuple[str,str],...]
    outcomes:tuple[GoalOverlayOutcome,...]
    singleton_ranges:tuple[SingletonSlotRange,...]
    requires_fit_revalidation:bool
    work:int
    current_work:int
    search_work:int
    verification_work:int
    witness_work:int
    complete:bool
    method:str
    evidence:str
    finite_declared_universe_only:bool=True
    possible_worlds_complete:bool=False
    full_minimal_family_claim:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class GoalOverlayVerification:
    ok:bool
    reason:str
    work:int

class _DirectSlots(_Slots):
    """Strong direct overlay: at most two selected proposals checked per slot.

    Shared actual closed lookups are query-local; selected alternatives never
    stored as actual rows, source groups, or persistent state.
    """
    def configure(self,mask):
        self.m.charge();self.mask=mask;self.active=[]
        x=mask
        while x:
            self.m.charge();bit=x&-x;idx=bit.bit_length()-1;x^=bit
            self.active.append(self.p[idx])
    def selected(self,a,p,mask,witness=False,strict=True):
        if mask!=self.mask:raise _Refuse('overlay_selection_mismatch')
        g=self.actual(a,p);self.m.charge(len(g)+len(self.active));out={v:HypotheticalHop(a,p,v,rs) if witness else None for v,rs in g.items()}
        for z in self.active:
            if (z.subject,z.predicate)==(a,p) and z.object not in out:out[z.object]=HypotheticalHop(a,p,z.object,(),z.id) if witness else None
        if strict and self.w.schema[p].functional and len(out)>1:raise _Conflict
        return out
    def proposal_conflicts(self,mask):
        if mask!=self.mask:raise _Refuse('overlay_selection_mismatch')
        for p in self.active:
            self.m.charge()
            if self.w.schema[p.predicate].functional:self.selected(p.subject,p.predicate,mask)


def _scenarios(proposals,pairs,b,m):
    if type(pairs) is not tuple or len(pairs)>1984:raise _Stop('explicit_pair_limit')
    ix={p.id:i for i,p in enumerate(proposals)};m.charge(len(ix));out=[1<<i for i in range(len(proposals))];seen=set(out)
    for z in pairs:
        m.charge()
        if type(z) is not tuple or len(z)!=2 or not all(type(x) is str and x in ix for x in z):raise _Refuse('invalid_explicit_pair')
        i,j=(ix[x] for x in z);mask=(1<<i)|(1<<j)
        if i==j or mask in seen or (proposals[i].subject,proposals[i].predicate)==(proposals[j].subject,proposals[j].predicate):raise _Refuse('duplicate_or_same_slot_pair')
        seen.add(mask);out.append(mask)
    if len(out)>2048:raise _Stop('scenario_limit')
    m.charge(len(out));return tuple(out)


def _packed(s,productions,root,scenarios,targets,b,m):
    n=len(scenarios);words=max(1,(n+63)//64);allbits=(1<<n)-1
    by=_by(productions,m);bits=[0]*len(s.p);m.charge(len(bits));slot_options={};invalid=0
    for k,mask in enumerate(scenarios):
        x=mask
        while x:
            m.charge(words);bit=x&-x;x^=bit;bits[bit.bit_length()-1]|=1<<k
    # Prequalify touched functional slots including currently unreachable slots.
    def options(a,p):
        m.charge();key=a,p
        if key in slot_options:return slot_options[key]
        if len(slot_options)>=b.max_slots:raise _Stop('packed_slot_limit')
        g=s.actual(a,p);m.charge(words*len(g));v={x:allbits for x in g};touched=0
        for i,z in s.proposed.get(key,()):
            m.charge(words);v[z.object]=v.get(z.object,0)|bits[i];touched|=bits[i]
        clash=0
        if s.w.schema[p].functional:
            prev=0
            for vv in v.values():m.charge(words);clash|=prev&vv;prev|=vv
        item=(v,clash,touched);slot_options[key]=item;return item
    for a,p in s.functional_masks:
        v,clash,touched=options(a,p);m.charge(words);invalid|=clash&touched
    if not scenarios:return (),0
    active=allbits&~invalid;m.charge(words)
    if active and b.max_product_states<1:raise _Stop('packed_product_root_limit')
    table={root:active} if active else {};pending=dict(table);todo=deque([root]) if active else deque();support=active.bit_count();out={t:0 for t in targets};m.charge(len(out)+words)
    if support>b.max_symbolic_states:raise _Stop('packed_scenario_state_limit')
    while todo:
        x=todo.popleft();fresh=pending.pop(x);m.charge(words);fresh&=~invalid
        if not fresh:continue
        vs,clash,_=options(x.subject,x.predicate);m.charge(words);invalid|=fresh&clash;fresh&=~invalid
        for t in targets:m.charge(words);out[t]|=fresh&vs.get(t,0)
        for p in by[x.predicate]:
            m.charge(words);run=fresh&~invalid
            if not run:continue
            if p.guard:
                gp,gv=p.guard;v,clash,_=options(x.subject,gp);m.charge(words);invalid|=run&clash;run&=v.get(gv,0)&~invalid
                if not run:continue
            front={x.subject:run}
            for pred in p.prefix:
                nxt={}
                for a,mask in front.items():
                    opts,clash,_=options(a,pred);m.charge(words);invalid|=mask&clash;mask&=~invalid
                    for v,avail in opts.items():
                        m.charge(words);z=mask&avail
                        if z:
                            if v not in nxt and len(nxt)>=b.max_prefix_entries:raise _Stop('packed_prefix_limit')
                            nxt[v]=nxt.get(v,0)|z
                front=nxt
                if not front:break
            if p.tail is None:
                for t in targets:m.charge(words);out[t]|=front.get(t,0)&~invalid
            else:
                for v,reach in front.items():
                    y=ProductState(v,p.tail);m.charge(words);delta=reach&~invalid&~table.get(y,0)
                    if not delta:continue
                    if y not in table and len(table)>=b.max_product_states:raise _Stop('packed_product_limit')
                    support+=delta.bit_count();m.charge(words)
                    if support>b.max_symbolic_states:raise _Stop('packed_scenario_state_limit')
                    table[y]=table.get(y,0)|delta
                    if y not in pending:todo.append(y)
                    pending[y]=pending.get(y,0)|delta
    # Requested output is exact goal membership, not a materialized copy
    # of each scenario's graph. Independent literal closure checks all enabled
    # transitions for each scenario; do not retain their per-scenario states.
    ans=[]
    for k in range(n):
        bit=1<<k;m.charge(words)
        if invalid&bit:ans.append((True,frozenset()));continue
        m.charge(words*len(out))
        ans.append((False,frozenset(t for t,x in out.items() if x&bit)))
    return tuple(ans),support


def _reverse_packed(s,productions,root,scenarios,targets,b,m):
    """Independent potential product graph, backward acceptance/conflict LFP.

    Edges carry exact scenario-condition masks, including observed-only guard
    eligibility. Potential discovery may overinclude states reached only by
    differing scenario masks; backward intersections ensure each path uses one
    fixed scenario. A reachable clash makes that scenario unqualified. This
    uses no forward producer state/bits/slot cache.
    """
    n=len(scenarios);words=max(1,(n+63)//64);allbits=(1<<n)-1
    if not n:return ()
    by=_by(productions,m);which=defaultdict(int)
    for k,mask in enumerate(scenarios):
        x=mask
        while x:
            m.charge(words);bit=x&-x;x^=bit;which[bit.bit_length()-1]|=1<<k
    cache={}
    def slot(a,p):
        m.charge();key=a,p
        if key in cache:return cache[key]
        if len(cache)>=b.max_slots:raise _Stop('reverse_overlay_slot_limit')
        actual=s.actual(a,p);m.charge(words*len(actual));v={x:allbits for x in actual};touched=0;bad=allbits if s.w.schema[p].functional and len(actual)>1 else 0
        for i,z in s.proposed.get(key,()):
            m.charge(words);mask=which[i];touched|=mask;v[z.object]=v.get(z.object,0)|mask
            if s.w.schema[p].functional and actual and z.object not in actual:bad|=mask
        # All scenario pairs are distinct-slot and every scenario has <=2
        # proposals, so no previously empty slot receives two new values.
        cache[key]=(v,bad,touched);return cache[key]
    touched_bad=0
    for a,p in s.functional_masks:
        _,bad,touched=slot(a,p);m.charge(words);touched_bad|=bad&touched
    available=allbits&~touched_bad;m.charge(words)
    if not available:
        m.charge(n*words);return tuple((True,frozenset()) for _ in scenarios)
    if b.max_product_states<1:raise _Stop('reverse_overlay_root_limit')
    potential={root};todo=deque([root]);parents=defaultdict(dict);seeds=defaultdict(int);edges=0;support=0;CONFLICT=None
    def seed(x,t,mask):
        nonlocal support
        m.charge(words);mask&=available;k=x,t
        delta=mask&~seeds.get(k,0)
        if delta:
            support+=delta.bit_count();m.charge(words)
            if support>b.max_symbolic_states:raise _Stop('reverse_overlay_acceptance_limit')
            seeds[k]|=delta
    while todo:
        x=todo.popleft();m.charge(words);obs,bad,_=slot(x.subject,x.predicate);seed(x,CONFLICT,bad)
        for t in targets:seed(x,t,obs.get(t,0))
        for p in by[x.predicate]:
            m.charge(words);enabled=available
            if p.guard:
                gp,gv=p.guard;v,bad,_=slot(x.subject,gp);seed(x,CONFLICT,bad);enabled=v.get(gv,0)&available&~bad
                if not enabled:continue
            front={x.subject:enabled}
            for pred in p.prefix:
                nxt={}
                for a,mask in front.items():
                    opts,bad,_=slot(a,pred)
                    # admitted extensional path roles are set-valued; a
                    # functional path must never be smuggled into this grammar.
                    if s.w.schema[pred].functional or bad:raise _Refuse('functional_prefix_not_admitted')
                    for v,edge in opts.items():
                        m.charge(words);z=mask&edge
                        if z:
                            if v not in nxt and len(nxt)>=b.max_prefix_entries:raise _Stop('reverse_overlay_prefix_limit')
                            nxt[v]=nxt.get(v,0)|z
                front=nxt
                if not front:break
            if p.tail is None:
                for t in targets:seed(x,t,front.get(t,0))
            else:
                for v,mask in front.items():
                    y=ProductState(v,p.tail);m.charge(words)
                    if y not in potential:
                        if len(potential)>=b.max_product_states:raise _Stop('reverse_overlay_product_limit')
                        potential.add(y);todo.append(y)
                    if x not in parents[y]:
                        edges+=1
                        if edges>b.max_prefix_entries:raise _Stop('reverse_overlay_edge_limit')
                    parents[y][x]=parents[y].get(x,0)|mask
    m.charge(len(seeds));agenda=deque(seeds);pending=dict(seeds);table=dict(seeds)
    while agenda:
        y,t=agenda.popleft();delta=pending.pop((y,t));m.charge(words)
        for x,edge in parents[y].items():
            m.charge(words);k=x,t;z=delta&edge&~table.get(k,0)
            if z:
                support+=z.bit_count();m.charge(words)
                if support>b.max_symbolic_states:raise _Stop('reverse_overlay_acceptance_limit')
                table[k]=table.get(k,0)|z
                if k not in pending:agenda.append(k)
                pending[k]=pending.get(k,0)|z
    bad=touched_bad|table.get((root,CONFLICT),0);m.charge(words)
    result=[]
    for k in range(n):
        bit=1<<k;m.charge(words)
        if bad&bit:result.append((True,frozenset()));continue
        m.charge(words*len(targets));result.append((False,frozenset(t for t in targets if table.get((root,t),0)&bit)))
    return tuple(result)


def _bfs_overlay(s,by,root,mask,targets,b,m,*,paths=False):
    s.configure(mask);seen={root};todo=deque([root]);parents={root:(None,None,(),None,0)} if paths else {};goals=set();chosen={}
    if b.max_product_states<1:raise _Stop('overlay_root_limit')
    def keep(v,x,p,g,hs,obs):
        m.charge()
        if v not in targets:return
        if v not in goals:
            goals.add(v)
            if paths:chosen[v]=HypotheticalStep(x,p,g,hs,None,obs)
    try:
        s.proposal_conflicts(mask)
        while todo:
            x=todo.popleft();m.charge();rank=parents[x][4] if paths else 0
            for v,h in s.selected(x.subject,x.predicate,mask,paths).items():keep(v,x,None,None,(),h)
            for p in by[x.predicate]:
                m.charge();guard=None
                if p.guard:
                    gp,gv=p.guard;g=s.selected(x.subject,gp,mask,paths)
                    if gv not in g:continue
                    guard=g[gv]
                front={x.subject:()}
                for role in p.prefix:
                    nxt={}
                    for u,prior in front.items():
                        for v,h in s.selected(u,role,mask,paths).items():
                            m.charge()
                            if v not in nxt:
                                if len(nxt)>=b.max_prefix_entries:raise _Stop('multi_goal_prefix_limit')
                                if paths:m.charge(len(prior)+1)
                                nxt[v]=prior+(h,) if paths else ()
                    front=nxt
                    if not front:break
                for v,hs in front.items():
                    m.charge()
                    if p.tail is None:keep(v,x,p.key,guard,hs,None)
                    else:
                        y=ProductState(v,p.tail)
                        if y not in seen:
                            if len(seen)>=b.max_product_states or (paths and rank+1>b.max_rank):raise _Stop('multi_goal_rank_or_product_limit')
                            seen.add(y);todo.append(y)
                            if paths:parents[y]=(x,p.key,hs,guard,rank+1)
        witness={}
        if paths:
            for t,st in chosen.items():
                route=[st];y=st.state
                while y!=root:
                    m.charge();x,k,hs,g,_=parents[y];route.append(HypotheticalStep(x,k,g,hs,y));y=x
                route.reverse();witness[t]=tuple(route)
        m.charge(len(goals)+len(seen));return (False,frozenset(goals)),witness,len(seen)
    except _Conflict:return (True,frozenset()),{},len(seen)


def _literal_overlay(s,by,root,mask,targets,b,m):
    # Independent depth-first set closure, not producer parents, packed
    # transitions, or retained state masks. Strong typed index paid once.
    s.configure(mask);pending=[root];seen={root};goals=set()
    if b.max_product_states<1:raise _Stop('literal_root_limit')
    try:
        s.proposal_conflicts(mask)
        while pending:
            x=pending.pop();m.charge();actual=s.selected(x.subject,x.predicate,mask);m.charge(len(actual));goals.update(targets&actual.keys())
            for p in by[x.predicate]:
                m.charge()
                if p.guard:
                    gp,gv=p.guard
                    if gv not in s.selected(x.subject,gp,mask):continue
                # Ordered-set frontier (keys only). The already charged
                # canonical actual row ID order, caller proposal tuple and
                # production order determine insertion order; no hash-set
                # iteration can alter which conflict terminates this DFS.
                front={x.subject:None}
                for role in p.prefix:
                    nxt={}
                    for u in front:
                        vs=s.selected(u,role,mask);m.charge(len(vs));nxt.update(vs)
                        if len(nxt)>b.max_prefix_entries:raise _Stop('literal_prefix_limit')
                    front=nxt
                    if not front:break
                m.charge(len(front))
                if p.tail is None:goals.update(targets&front.keys())
                else:
                    for v in front:
                        y=ProductState(v,p.tail)
                        if y not in seen:
                            if len(seen)>=b.max_product_states:raise _Stop('literal_product_limit')
                            seen.add(y);pending.append(y)
        m.charge(len(goals)+len(seen));return (False,frozenset(goals)),len(seen)
    except _Conflict:return (True,frozenset()),len(seen)


def _used(witness,m):
    ids=set()
    for st in witness:
        m.charge(1+len(st.hops))
        for h in (*st.hops,st.guard,st.observed_seed):
            if h is not None and h.proposal_id is not None:ids.add(h.proposal_id)
    return ids


def evaluate_hypothetical_goal_overlays(binding,world,pin,query,laws,*,targets,proposals,declared_universe,total_work_units,method,evidence,pairs=(),budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(declared_universe) is not bool or type(method) is not str or method not in ('literal','packed','packed_reverse') or type(evidence) is not str or evidence not in ('membership','witness'):raise ValueError('explicit bounded goal overlay operation required')
    pre=_Meter(total_work_units);base=sw=vw=ww=0;m=None;phase='search';start=0
    def finish(status,reason,current=(),outcomes=(),ranges=(),fit=False,complete=False):
        r=GoalOverlayResult(status,reason,pin,query,targets if type(targets) is tuple and len(targets)<=32 else (),proposals if type(proposals) is tuple and len(proposals)<=64 else (),pairs if type(pairs) is tuple and len(pairs)<=1984 else (),current,outcomes,ranges,fit,pre.work+base+sw+vw+ww,base,pre.work+sw,vw,ww,complete,method,evidence)
        assert r.work<=total_work_units;return r
    if not declared_universe:return finish('refused','explicit_finite_proposal_universe_required')
    try:
        if type(targets) is not tuple or not 1<=len(targets)<=32 or not all(_name(x) for x in targets) or len(set(targets))!=len(targets):raise _Refuse('explicit_distinct_known_goal_tuple_required')
        # Shared proposal type validation once, direct self prohibition for
        # every requested target, not once per target and proposal.
        _validate(binding,world,pin,query,targets[0],proposals,hypothetical_budget,pre)
        goalset=frozenset(targets);pre.charge(len(targets)+len(proposals))
        if any(world.entities.get(t)!=world.schema[query.predicate].target for t in targets):raise _Refuse('ill_typed_goal')
        if any((p.subject,p.predicate)==(query.subject,query.predicate) and p.object in goalset for p in proposals):raise _Refuse('direct_target_self_observation_unqualified')
        scenarios=_scenarios(proposals,pairs,hypothetical_budget,pre)
        if len(scenarios)*len(targets)>65536:raise _Stop('goal_overlay_result_limit')
        r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-pre.work,budget.max_work_units)),catalog_budget=catalog_budget);base=r.work
        if not r.complete:return finish(r.status,r.reason)
        v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-pre.work-base,budget.max_work_units)),catalog_budget=catalog_budget);base+=v.work
        if not v.ok:return finish('deferred',v.reason)
        m=_Meter(total_work_units-pre.work-base);m.charge(len(r.values)+len(targets));cur={x.object:x.status for x in r.values};current=tuple((t,cur.get(t,'unknown')) for t in targets);unknown=goalset-cur.keys()
        root=ProductState(query.subject,query.predicate);keys={p.key for p in r.productions};m.charge(len(keys)+len(laws)+sum(len(l.fit_versions) for l in laws));fit=any(any(scope==pin.context for scope,_ in law.fit_versions) for law in laws if law.key in keys)
        s=_DirectSlots(world,pin,proposals,hypothetical_budget,m);ind=_DirectSlots(world,pin,proposals,hypothetical_budget,m)
        by=_by(r.productions,m)
        if method in ('packed','packed_reverse'):pred,_=_packed(s,r.productions,root,scenarios,targets,hypothetical_budget,m)
        else:
            pred=[];states=0
            for mask in scenarios:
                a,_,n=_bfs_overlay(s,by,root,mask,goalset,hypothetical_budget,m);states+=n
                if states>hypothetical_budget.max_symbolic_states:raise _Stop('literal_scenario_state_limit')
                pred.append(a)
            pred=tuple(pred)
        sw=m.work;phase='verification';start=m.work
        if method=='packed_reverse':checked=_reverse_packed(ind,r.productions,root,scenarios,targets,hypothetical_budget,m)
        else:
            checked=[];verify_by=_by(r.productions,m);states=0
            for mask in scenarios:
                z,n=_literal_overlay(ind,verify_by,root,mask,goalset,hypothetical_budget,m);states+=n
                if states>hypothetical_budget.max_symbolic_states:raise _Stop('independent_scenario_state_limit')
                checked.append(z)
            checked=tuple(checked)
        m.charge(len(checked)*(1+len(targets)))
        if checked!=pred:raise _Refuse('packed_or_literal_current_overlay_mismatch')
        if any(not z[0] and not (goalset&cur.keys())<=z[1] for z in checked):raise _Refuse('current_goal_lost_in_valid_positive_overlay')
        vw=m.work-start;phase='witness';start=m.work
        out=[];ranges=defaultdict(list);ix={p.id:i for i,p in enumerate(proposals)};m.charge(len(ix))
        for mask,z in zip(scenarios,checked):
            iii=[];xmask=mask
            while xmask:
                m.charge();bit=xmask&-xmask;xmask^=bit;iii.append(bit.bit_length()-1)
            ids=tuple(proposals[i].id for i in iii);m.charge(len(targets));wits=[];cw=None;cu=()
            if evidence=='witness':
                if z[0]:
                    s.configure(mask);ind.configure(mask);cw=_witness(s,r.productions,root,mask,hypothetical_budget,m)
                    if cw is None:raise _Refuse('missing_overlay_conflict_witness')
                    used=_used(cw.path,m)|set(cw.triggering_proposal_ids)
                    if not used or not used<=set(ids):raise _Refuse('foreign_or_empty_conflict_witness')
                    cu=tuple(i for i in ids if i in used);sm=sum(1<<ix[i] for i in cu);ind.configure(sm);_replay_witness(ind,r.productions,root,sm,cw,m,hypothetical_budget)
                elif z[1]&unknown:
                    a,witness,_=_bfs_overlay(s,by,root,mask,goalset,hypothetical_budget,m,paths=True)
                    if a!=z:raise _Refuse('multi_goal_witness_membership_mismatch')
                    for t in targets:
                        if t not in z[1]&unknown:continue
                        w=witness[t];used=_used(w,m)
                        if not used or not used<=set(ids):raise _Refuse('foreign_or_empty_new_goal_witness')
                        u=tuple(i for i in ids if i in used);sm=sum(1<<ix[i] for i in u);ind.configure(sm);_verify_witness(ind,r.productions,root,t,sm,w,m,hypothetical_budget)
                        wits.append(GoalOverlayWitness(t,u,w))
            goals=() if z[0] else tuple((t,('already_current_'+cur[t]) if t in cur else 'hypothetically_available' if t in z[1] else 'unavailable_in_declared_overlay') for t in targets)
            out.append(GoalOverlayOutcome(ids,'conflicting_overlay' if z[0] else 'compatible_overlay',goals,tuple(wits),cw,cu))
            if len(ids)==1:
                p=proposals[ix[ids[0]]];ranges[p.subject,p.predicate].append(None if z[0] else z[1]&unknown)
        result_ranges=[];m.charge(len(ranges))
        for (a,p),opts in ranges.items():
            valid=[x for x in opts if x is not None];m.charge(len(opts)+len(targets)*len(valid));common=set.intersection(*(set(x) for x in valid)) if valid else set();possible=set.union(*(set(x) for x in valid)) if valid else set()
            result_ranges.append(SingletonSlotRange(a,p,len(opts),len(valid),len(opts)-len(valid),min(map(len,valid)) if valid else None,max(map(len,valid)) if valid else None,tuple(t for t in targets if t in common),tuple(t for t in targets if t in possible)))
        ww=m.work-start
        return finish('complete_finite_goal_overlays','current_complete_and_independent_strict_overlay_membership',current,tuple(out),tuple(result_ranges),fit,True)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        if m is not None:
            if phase=='search':sw=m.work
            elif phase=='verification':vw=m.work-start
            else:ww=m.work-start
        return finish('deferred' if isinstance(ex,_Stop) else 'refused',str(ex))


def _compare_shape(r,reference,b,m):
    """Meter exact independent semantic-record comparison and reject forged
    false-like flags / oversized nested caller objects before equality."""
    def fail():raise _Refuse('invalid_overlay_receipt_shape')
    def texts(xs,cap):
        if type(xs) is not tuple or len(xs)>cap:fail()
        m.charge(1+len(xs))
        if not all(type(x) is str for x in xs):fail()
    def goalpairs(xs,cap):
        if type(xs) is not tuple or len(xs)>cap:fail()
        m.charge(1+len(xs))
        for x in xs:texts(x,2)
    def flags(x,names):
        m.charge(len(names))
        if any(getattr(x,k) is not False for k in names):fail()
    def receipts(rs):
        if type(rs) is not tuple or len(rs)>b.max_rows:fail()
        m.charge(1+len(rs))
        if any(type(x) is not Receipt or not all(type(v) is str for v in (x.id,x.source,x.version,x.scope_version)) for x in rs):fail()
    def state(x):
        m.charge()
        if x is not None and (type(x) is not ProductState or type(x.subject) is not str or type(x.predicate) is not str):fail()
    def hop(x):
        m.charge()
        if x is None:return
        if type(x) is not HypotheticalHop or not all(type(v) is str for v in (x.subject,x.predicate,x.object)) or x.proposal_id is not None and type(x.proposal_id) is not str:fail()
        receipts(x.actual_receipts)
    def path(xs):
        if type(xs) is not tuple or len(xs)>b.max_rank+1:fail()
        m.charge(1+len(xs))
        for st in xs:
            if type(st) is not HypotheticalStep or st.law is not None and type(st.law) is not str or type(st.hops) is not tuple or len(st.hops)>4:fail()
            state(st.state);state(st.tail);hop(st.guard);hop(st.observed_seed);m.charge(len(st.hops))
            for h in st.hops:hop(h)
    flags(r,('possible_worlds_complete','full_minimal_family_claim','hkb_support_qualified','execution_permitted','write_permitted'))
    if r.finite_declared_universe_only is not True or type(r.requires_fit_revalidation) is not bool or not all(type(x) is str for x in (r.status,r.reason,r.method,r.evidence)) or r.method not in ('literal','packed','packed_reverse') or type(r.pin) is not CatalogPin or type(r.query) is not Query:fail()
    m.charge(10)
    if not all(type(x) is str for x in (r.pin.owner,r.pin.generation,r.pin.context,r.pin.scope_version,r.pin.catalog_digest,r.pin.source_sha256,r.query.subject,r.query.predicate)) or type(r.pin.law_count) is not int or r.query.object is not None:fail()
    texts(r.targets,32);goalpairs(r.current_goals,32);goalpairs(r.pairs,1984)
    if type(r.proposals) is not tuple or len(r.proposals)>b.max_proposals:fail()
    m.charge(len(r.proposals))
    if not all(type(p) is Proposal and all(type(x) is str for x in (p.id,p.subject,p.predicate,p.object)) for p in r.proposals):fail()
    if any(type(x) is not int or x<0 for x in (r.work,r.current_work,r.search_work,r.verification_work,r.witness_work)) or r.work!=r.current_work+r.search_work+r.verification_work+r.witness_work:fail()
    if type(r.outcomes) is not tuple or len(r.outcomes)!=len(reference.outcomes) or type(r.singleton_ranges) is not tuple or len(r.singleton_ranges)!=len(reference.singleton_ranges):fail()
    m.charge(len(r.outcomes)+len(r.singleton_ranges))
    for z in r.outcomes:
        if type(z) is not GoalOverlayOutcome or type(z.status) is not str or type(z.witnesses) is not tuple or len(z.witnesses)>32:fail()
        texts(z.proposal_ids,2);goalpairs(z.goals,32);texts(z.conflict_used_proposal_ids,2);flags(z,('execution_permitted','write_permitted'))
        for w in z.witnesses:
            m.charge()
            if type(w) is not GoalOverlayWitness or type(w.target) is not str or type(w.epistemic_status) is not str:fail()
            flags(w,('execution_permitted','write_permitted'));texts(w.used_proposal_ids,2);path(w.path)
        cw=z.conflict_witness
        if cw is not None:
            m.charge()
            if type(cw) is not ConflictWitness or not all(type(x) is str for x in (cw.kind,cw.subject,cw.predicate)) or cw.law is not None and type(cw.law) is not str or type(cw.values) is not tuple or len(cw.values)>b.max_rows+2:fail()
            state(cw.state);path(cw.path);texts(cw.triggering_proposal_ids,2);m.charge(len(cw.values))
            for v in cw.values:
                if type(v) is not ConflictValue or type(v.object) is not str:fail()
                receipts(v.actual_receipts);texts(v.selected_proposal_ids,2)
    for a in r.singleton_ranges:
        m.charge()
        if type(a) is not SingletonSlotRange or type(a.subject) is not str or type(a.predicate) is not str or not all(type(x) is int and x>=0 for x in (a.alternative_count,a.compatible_count,a.conflicting_count)) or not all(x is None or type(x) is int and x>=0 for x in (a.min_new_goals_valid,a.max_new_goals_valid)):fail()
        texts(a.common_new_goals_valid,32);texts(a.possible_new_goals_valid,32)


def verify_hypothetical_goal_overlays(binding,world,pin,query,laws,result,*,targets,proposals,declared_universe,total_work_units,evidence,pairs=(),budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded overlay replay work required')
    if type(result) is not GoalOverlayResult or result.complete is not True:return GoalOverlayVerification(False,'incomplete_or_foreign_overlay_result',0)
    x=evaluate_hypothetical_goal_overlays(binding,world,pin,query,laws,targets=targets,proposals=proposals,declared_universe=declared_universe,total_work_units=total_work_units,method='literal',evidence=evidence,pairs=pairs,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget)
    if not x.complete:return GoalOverlayVerification(False,x.reason,x.work)
    m=_Meter(total_work_units-x.work)
    try:
        _compare_shape(result,x,hypothetical_budget,m);_compare_shape(x,result,hypothetical_budget,m)
        ok=replace(x,work=result.work,current_work=result.current_work,search_work=result.search_work,verification_work=result.verification_work,witness_work=result.witness_work,method=result.method)==result
        return GoalOverlayVerification(ok,'independent_literal_all_goal_overlay_replay' if ok else 'overlay_membership_or_witness_mismatch',x.work+m.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return GoalOverlayVerification(False,str(ex),x.work+m.work)
