"""Query-local ordering of a fixed independently verified evidence union.

Area under conditional completed-route utility over observation prefixes. No
source identity or availability is inferred; no external action or HKB write.
"""
from dataclasses import dataclass
from functools import lru_cache
from .nested_evidence_schedule import (schedule_nested_evidence, _Meter, _Limit, _Invalid)
from .nested_evidence_obligations import _pin_ok
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class OrderedObservation:
    kind:str
    proposition:object
    ordinal:int
    conditional_utility:int
    completed_targets:tuple[object,...]

@dataclass(frozen=True)
class EvidenceOrder:
    status:str
    reason:str
    schedule:object
    method:str
    steps:tuple[OrderedObservation,...]
    prefix_area:int
    optimal:bool
    terminal_utility:int
    revalidation_gated_targets:tuple[object,...]
    stop_after:int|None
    work_units:int
    order_work:int
    states:int
    final_current_pin_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    scenario_available_prefix:int|None=None
    scenario_prefix_utility:int|None=None
    scenario_requires_replan:bool=False

class _Order:
    def __init__(self,schedule,m,state_cap):
        self.s=schedule;self.m=m;self.cap=state_cap;self.states=0
        self.atoms=[];self.start={};self.pred=[];self.masks=[];self.gated=[]
        for r in schedule.selected:
            k=r.kind,r.proposition; self.start[k]=len(self.atoms),r.observation_count
            for j in range(r.observation_count):
                m.charge();i=len(self.atoms);self.atoms.append((r.kind,r.proposition,j+1));self.pred.append(0 if j==0 else 1<<(i-1))
        self.words=max(1,(len(self.atoms)+63)//64);self.full=(1<<len(self.atoms))-1
        current={}
        for r in schedule.planner.routes:
            m.charge();current[r.object,r.mode,r.head_group]=r
        for covered in schedule.covered:
            t=covered.target; r=current[t.object,t.mode,t.head_group];opts=set();gated=False
            for p in r.alternatives:
                m.charge();mask=0
                for req in p.requirements:
                    m.charge(self.words);a=self.start.get((req.kind,req.proposition))
                    if a is None or a[1]<req.observation_count:break
                    mask|=((1<<req.observation_count)-1)<<a[0]
                else:
                    if p.requires_fit_revalidation:gated=True
                    else:opts.add(mask)
            if opts:self.masks.append((t,m.canonical(opts)))
            elif gated:self.gated.append(t)
            else:raise _Invalid('fixed_union_route_missing')
        self.cache={}
    def coverage(self,mask):
        if mask not in self.cache:
            self.m.charge();gain=0;targets=[]
            for t,opts in self.masks:
                for req in opts:
                    self.m.charge(self.words)
                    if mask&req==req:gain+=t.utility;targets.append(t);break
            self.cache[mask]=gain,tuple(targets)
        else:self.m.charge()
        return self.cache[mask]
    def frontier(self,mask):
        for i,p in enumerate(self.pred):
            self.m.charge(self.words)
            if not (mask>>i)&1 and (not p or mask&p):yield i
    def exact(self):
        if len(self.atoms)>64:raise _Limit('order_exact_atom_limit')
        choice={}
        @lru_cache(None)
        def dp(mask):
            self.m.charge();self.states+=1
            if self.states>self.cap:raise _Limit('order_state_limit')
            if mask==self.full:return 0
            best=-1
            for i in self.frontier(mask):
                nxt=mask|(1<<i);g,_=self.coverage(nxt);v=g+dp(nxt)
                self.m.charge()
                # Canonical increasing frontier: first equal-valued choice
                # is lexicographically minimal independent of suffix.
                if v>best:best=v;choice[mask]=i
            return best
        dp(0);mask=0;out=[]
        while mask!=self.full:
            self.m.charge(self.words);i=choice[mask];out.append(i);mask|=1<<i
        return tuple(out)
    def greedy(self,method):
        mask=0;out=[]
        while mask!=self.full:
            g,_=self.coverage(mask);best=None;pack=None
            # strongest package ratio: score marginal coverage of every
            # remaining complete AND alternative, not just immediate gain.
            if method in ('package','critical'):
                for t,opts in self.masks:
                    for req in opts:
                        self.m.charge(self.words);missing=req&~mask
                        if not missing:continue
                        v,_=self.coverage(mask|missing);n=missing.bit_count()
                        if v==g:continue
                        if pack is None or (v-g)*pack[1]>pack[0]*n or ((v-g)*pack[1]==pack[0]*n and (v-g,-n,-missing)>(pack[0],-pack[1],-pack[2])):pack=v-g,n,missing
            for i in self.frontier(mask):
                bit=1<<i;v,_=self.coverage(mask|bit);critical=0
                if method=='critical':
                    # optimistic shared-prerequisite score; each route counted
                    # once at its nearest remaining alternative containing bit.
                    for t,opts in self.masks:
                        shortest=None;already=False
                        for req in opts:
                            self.m.charge(self.words);r=req&~mask
                            if not r:already=True;break
                            if r&bit:shortest=r.bit_count() if shortest is None else min(shortest,r.bit_count())
                        if not already and shortest:critical+=1024*t.utility//shortest
                rank=(v-g,critical,int(pack is not None and bool(pack[2]&bit)),-i)
                if best is None or rank>best[0]:best=rank,i
            if best is None:raise _Invalid('order_prefix_deadlock')
            i=best[1];out.append(i);mask|=1<<i
        return tuple(out)
    def materialize(self,order,stop_utility):
        mask=0;area=0;steps=[];stop=0 if stop_utility==0 else None
        for ordinal,i in enumerate(order,1):
            self.m.charge(self.words);bit=1<<i
            if mask&bit or self.pred[i] and not mask&self.pred[i]:raise _Invalid('order_invalid_prefix')
            mask|=bit;g,targets=self.coverage(mask);area+=g
            steps.append(OrderedObservation(*self.atoms[i],g,targets))
            if stop is None and stop_utility is not None and g>=stop_utility:stop=ordinal
        if mask!=self.full:raise _Invalid('order_incomplete_union')
        return tuple(steps),area,stop

def order_nested_evidence(world,query,*,binding,catalog,pin,laws,total_work_units,observation_budget,
        order_method='exact',max_states=65536,stop_utility=None,availability_scenario=None,**kwargs):
    """Internally issue fixed certified optimal union then order it, one call.

    `stop_after` is an optimistic conditional milestone, never an executed
    stopping decision. Missing observation => stop/replan; no prefix claim is
    valid until every required fresh observation has external qualification.
    """
    if order_method not in ('exact','marginal','package','critical') or type(max_states)is not int or not 1<=max_states<=262144:
        raise ValueError('bounded order method/state cap required')
    if stop_utility is not None and (type(stop_utility)is not int or stop_utility<0):raise ValueError('nonnegative utility threshold required')
    if availability_scenario is not None and (type(availability_scenario)is not tuple or len(availability_scenario)>8192 or any(type(x)is not bool for x in availability_scenario)):raise ValueError('explicit bounded hypothetical availability scenario required')
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded total work required')
    schedule=schedule_nested_evidence(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
        total_work_units=total_work_units,observation_budget=observation_budget,method='factored_components',**kwargs)
    m=None;model=None
    def finish(status,reason,steps=(),area=0,stop=None,ok=False,fee=0,scenario_prefix=None,scenario_utility=None,replan=False):
        work=m.work if m else 0;total=schedule.work_units+work+fee
        assert total<=total_work_units
        return EvidenceOrder(status,reason,schedule,order_method,steps,area,ok and order_method=='exact',
            steps[-1].conditional_utility if steps else 0,tuple(model.gated) if model else (),stop,total,work,model.states if model else 0,ok,scenario_available_prefix=scenario_prefix,scenario_prefix_utility=scenario_utility,scenario_requires_replan=replan)
    if not schedule.optimal or not schedule.final_current_pin_verified:return finish('deferred','qualified_optimal_union_required')
    try:
        base=schedule.planner.source.diagnostic.base.read
        fee=12+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in base.selection.declarations)+len(base.selection.dependency_roles)
        if fee>total_work_units-schedule.work_units:return finish('deferred','order_final_pin_reserve')
        m=_Meter(total_work_units-schedule.work_units-fee);model=_Order(schedule,m,max_states)
        order=model.exact() if order_method=='exact' else model.greedy(order_method)
        steps,area,stop=model.materialize(order,stop_utility)
        prefix=utility=None;replan=False
        if availability_scenario is not None:
            prefix=utility=0
            for i,step in enumerate(steps):
                m.charge()
                if i>=len(availability_scenario) or not availability_scenario[i]:
                    replan=True;break
                prefix=i+1;utility=step.conditional_utility
        if not _pin_ok(binding,catalog,world,pin,query,base.selection,base.nested):return finish('refused','order_final_pin_mismatch',fee=fee)
        return finish('order_complete','conditional_prefix_utility_only',steps,area,stop,True,fee,prefix,utility,replan)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
