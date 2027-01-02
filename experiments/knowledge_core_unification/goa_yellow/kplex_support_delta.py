"""Exact reversible k=3 support score/count delta, NOT quasi-clique.

Adding a feasible support group has <=2 selected complement neighbors. Only
the new group, those neighbors and selected neighbors of newly saturated
groups can change optimal count (<=7; in fact <=5). Precompute all state
changes and incident unknown-pair sum before mutation; precharge commit AND
undo. No repeated full support evaluator in branch recursion. Actual witness
and missing pairs independently audited against full verified current graph.
"""
from dataclasses import dataclass,replace
try:
    from .relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit,_groups_from_view,ENTRY)
    from .quotient_runs import (_make_run_quotient,_audit_actual_run,build_run_quotient,RunQueryResult)
    from .operators import SearchResult,MAX_VERTICES
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .budget_audit import audit_search_result
except ImportError:
    from relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit,_groups_from_view,ENTRY)
    from quotient_runs import (_make_run_quotient,_audit_actual_run,build_run_quotient,RunQueryResult)
    from operators import SearchResult,MAX_VERTICES
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from budget_audit import audit_search_result

MODES=('delta_direct','delta_pruned')

@dataclass(frozen=True)
class DeltaStats:
    steps: int=0
    rollbacks: int=0
    touched: int=0
    max_touched: int=0

@dataclass(frozen=True)
class _Delta:
    old_r: int
    new_r: int
    old_sat: int
    new_sat: int
    old_nonuniv: int
    new_nonuniv: int
    old_eligible: int
    new_eligible: int
    old_score: int
    new_score: int
    old_gap: int
    new_gap: int
    degrees: tuple
    counts: tuple

@dataclass(frozen=True)
class DeltaQueryResult:
    result: RunQueryResult
    delta: DeltaStats
    @property
    def work(self):return self.result.work
    @property
    def ok(self):return self.result.ok
    @property
    def search(self):return self.result.search
    @property
    def quotient(self):return self.result.quotient

class _State:
    def __init__(self,q,m):
        self.q=q;t=q.size;m.pay(4+4*t,2)
        self.mult=q.multiplicities;allg=(1<<t)-1;self.nonadj=[]
        for i,row in enumerate(q.rows):m.pay(2,4);self.nonadj.append(allg&~row&~(1<<i))
        self.degrees=[0]*t;self.counts=[0]*t;self.r=self.sat=self.nonuniv=self.eligible=self.score=self.gap=0
        self.steps=self.rollbacks=self.touched=self.max_touched=0
    def _incident(self,affected,r,changes,m):
        """Sum unknown edges incident to affected; each unordered edge once."""
        m.pay(2,1);todo=affected&r;value=0
        while todo:
            m.pay(3,5);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit;neighbors=self.nonadj[i]&r
            xi=changes.get(i,self.counts[i])
            while neighbors:
                m.pay(3,6);b=neighbors&-neighbors;j=b.bit_length()-1;neighbors^=b
                if not affected&b or i<j:value+=xi*changes.get(j,self.counts[j])
        return value
    def prepare(self,v,m):
        # No state mutation here, even on budget cutoff.
        m.pay(4,5);m.need(type(v) is int and 0<=v<self.q.size,'support_vertex')
        bit=1<<v;m.need(not(self.r&bit),'already_selected')
        if self.q.forbidden[v]&self.r:return None
        neighbors=self.nonadj[v]&self.r;dv=neighbors.bit_count()
        if dv>2:return None
        m.pay(4,5);new_r=self.r|bit;new_sat=self.sat;new_n=self.nonuniv;affected=bit|neighbors;deg=[(v,self.degrees[v],dv)]
        if dv:
            m.pay(1,1);new_n|=bit
            if dv==2:m.pay(0,1);new_sat|=bit
        todo=neighbors
        while todo:
            m.pay(4,6);b=todo&-todo;i=b.bit_length()-1;todo^=b;old=self.degrees[i]
            if old>=2:return None
            new=old+1;deg.append((i,old,new));new_n|=b
            if new==2:
                m.pay(1,3);new_sat|=b;affected|=self.nonadj[i]&new_r
        m.pay(2+2*len(deg),2);m.need(affected.bit_count()<=7 and not(affected&~new_r),'delta_affected_bound')
        dmap={i:new for i,_,new in deg};counts=[];new_counts={};new_e=self.eligible;score=self.score
        todo=affected
        while todo:
            m.pay(5,7);b=todo&-todo;i=b.bit_length()-1;todo^=b
            d=dmap.get(i,self.degrees[i]);old=self.counts[i];new_e&=~b
            if not d:new=self.mult[i]
            elif self.mult[i]>=2 and not(self.nonadj[i]&new_sat):
                m.pay(0,1);new=2;new_e|=b
            else:new=1
            counts.append((i,old,new));new_counts[i]=new;score+=new-old
        old_inc=self._incident(affected,self.r,{},m);new_inc=self._incident(affected,new_r,new_counts,m)
        m.pay(6+len(deg)+len(counts));gap=self.gap-old_inc+new_inc
        m.need(gap>=0 and score>=0,'delta_score_gap_invariant')
        return _Delta(self.r,new_r,self.sat,new_sat,self.nonuniv,new_n,self.eligible,new_e,self.score,score,self.gap,gap,tuple(deg),tuple(counts))
    def apply(self,d,m):
        # Commit + undo and retention in caller stack all prepaid as one
        # operation. If this pay fails, state unchanged. Undo never cutoff.
        m.pay(20+4*(len(d.degrees)+len(d.counts)))
        m.need((self.r,self.sat,self.nonuniv,self.eligible,self.score,self.gap)==
               (d.old_r,d.old_sat,d.old_nonuniv,d.old_eligible,d.old_score,d.old_gap),'stale_delta')
        for i,old,new in d.degrees:self.degrees[i]=new
        for i,old,new in d.counts:self.counts[i]=new
        self.r,self.sat,self.nonuniv,self.eligible,self.score,self.gap=d.new_r,d.new_sat,d.new_nonuniv,d.new_eligible,d.new_score,d.new_gap
        self.steps+=1;self.touched+=len(d.counts);self.max_touched=max(self.max_touched,len(d.counts))
    def undo(self,d):
        if (self.r,self.sat,self.nonuniv,self.eligible,self.score,self.gap)!=(d.new_r,d.new_sat,d.new_nonuniv,d.new_eligible,d.new_score,d.new_gap):
            raise AssertionError('delta rollback order')
        for i,old,new in d.degrees:self.degrees[i]=old
        for i,old,new in d.counts:self.counts[i]=old
        self.r,self.sat,self.nonuniv,self.eligible,self.score,self.gap=d.old_r,d.old_sat,d.old_nonuniv,d.old_eligible,d.old_score,d.old_gap
        self.rollbacks+=1
    def advance(self,v,m):
        d=self.prepare(v,m)
        if d is not None:self.apply(d,m)
        return d
    def stats(self):return DeltaStats(self.steps,self.rollbacks,self.touched,self.max_touched)


def _delta_solve(graph,q,budget,mode):
    if mode not in MODES or type(budget) is not int or budget<0:raise ValueError('mode or budget')
    n=graph.size;t=q.size;escrow=sum(_charges(n,t,0,0))
    if escrow>budget:return CountSolve('budget_exhausted','initial_output_audit_escrow',None,(),0,0,0,0,0,0,0),DeltaStats()
    m=_Meter(budget-escrow,t);best=tuple(0 for _ in range(t));bestsize=bestg=0;nodes=seedsize=reductions=forces=0
    complete=False;state=None
    def sum_mask(mask,counts):
        value=0
        while mask:
            m.pay(2,4);b=mask&-mask;i=b.bit_length()-1;mask^=b;value+=counts[i]
        return value
    def improve():
        nonlocal best,bestsize,bestg,escrow
        size=state.score;g=state.gap
        if size<=bestsize:return
        m.pay(6+t);new=sum(_charges(n,t,size,g))
        if m.work+new>budget:raise _Budget
        best,bestsize,bestg,escrow=tuple(state.counts),size,g,new;m.budget=budget-new
    def filter_candidates(p):
        nonlocal reductions
        todo=state.sat;before=p
        while todo:
            m.pay(2,6);b=todo&-todo;i=b.bit_length()-1;todo^=b;p&=~state.nonadj[i]
        todo=p
        while todo:
            m.pay(2,7);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if q.forbidden[i]&state.r or (state.nonadj[i]&state.r).bit_count()>2:
                m.pay(0,1);p&=~b
        m.pay(1,2);reductions+=(before&~p).bit_count()
        return p
    def upper_caps(p):
        caps=[]
        for i in range(t):
            m.pay(2,3);bit=1<<i
            if state.r&bit:caps.append(state.counts[i])
            elif p&bit:
                m.pay(1,2);miss=state.nonadj[i]&state.r
                caps.append(1 if miss&state.nonuniv else min(state.mult[i],2) if miss else state.mult[i])
            else:caps.append(0)
        return caps
    def weighted_reduce(p):
        nonlocal reductions
        caps=upper_caps(p);target=bestsize+1;need=max(0,target-3)
        while True:
            m.pay(2+t)
            if sum(caps)<target:return 0
            todo=state.r|p;reject=0
            while todo:
                m.pay(3,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                d=caps[i]-1+sum_mask(q.rows[i],caps)
                if d<need:
                    if state.r&bit:return 0
                    m.pay(1,1);reject|=bit;caps[i]=0
            if not reject:return p
            m.pay(1,3);p&=~reject;reductions+=reject.bit_count()
            if not p:return 0
    def expand(p):
        nonlocal nodes,forces
        m.pay(1);nodes+=1;improve();score=state.score
        p=filter_candidates(p)
        if not p:return
        m.pay(1)
        if score+sum_mask(p,state.mult)<=bestsize:return
        if mode=='delta_pruned':
            p=weighted_reduce(p)
            if not p:return
            m.pay(1,1);universal=0;todo=p;allpossible=state.r|p
            while todo:
                m.pay(2,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                if not (state.nonadj[i]&allpossible):m.pay(0,1);universal|=bit
            if universal:
                m.pay(1,3);forces+=universal.bit_count();todo=universal;deltas=[]
                try:
                    while todo:
                        m.pay(1,4);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                        d=state.advance(i,m)
                        if d is None:raise AssertionError('universal support delta')
                        deltas.append(d)
                    expand(p&~universal)
                finally:
                    for d in reversed(deltas):state.undo(d)
                return
        weight=sum_mask(p,state.mult)
        while p:
            m.pay(3,7)
            if score+weight<=bestsize:return
            bit=p&-p;i=bit.bit_length()-1;p^=bit;weight-=state.mult[i]
            d=state.advance(i,m)
            if d is None:raise AssertionError('filtered support delta')
            try:expand(p&~q.forbidden[i])
            finally:state.undo(d)
    try:
        state=_State(q,m);m.pay(1,2);allg=(1<<t)-1;deltas=[]
        try:
            for i in range(t):
                m.pay(2);d=state.advance(i,m)
                if d is not None:deltas.append(d);improve()
        finally:
            seedsize=bestsize
            for d in reversed(deltas):state.undo(d)
        if bestsize<n:expand(allg)
        complete=True
    except _Budget:pass
    if state is not None:
        if (state.r,state.sat,state.nonuniv,state.eligible,state.score,state.gap)!=(0,0,0,0,0,0) or state.steps!=state.rollbacks:
            raise AssertionError('unbalanced support delta')
        stats=state.stats()
    else:stats=DeltaStats()
    if bestsize==n:complete=True
    solver_work=m.work;solver_budget=m.budget;R,A,Q=_charges(n,t,bestsize,bestg)
    if escrow!=R+A+Q:raise AssertionError('output escrow mismatch')
    witness,missing,reconstruction=_reconstruct(graph,q,best,bestsize,bestg,budget-solver_work)
    if reconstruction!=R:raise AssertionError('reconstruction charge mismatch')
    search=SearchResult('max_kplex',witness,'complete' if complete else 'budget_exhausted',solver_work,solver_budget,bestsize if complete else n,missing,'hypothesis')
    count_audit=_count_audit(graph,q,best,witness,budget-solver_work-reconstruction)
    if count_audit!=Q:raise AssertionError('count audit charge mismatch')
    audit=audit_search_result(graph,search,operator='max_kplex',solver_budget=solver_budget,
                              audit_budget=budget-solver_work-reconstruction-count_audit,k=3)
    if not audit.ok:return CountSolve('refused','actual_witness_audit:'+audit.reason,None,(),solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces),stats
    if audit.work!=A:raise AssertionError('actual witness audit charge mismatch')
    return CountSolve('verified','actual_k3_delta_hypothesis',search,best,solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces),stats


def solve_delta_true_twins(graph,groups,*,budget:int,mode='delta_pruned'):
    q,parity=build_run_quotient(graph,groups,budget=budget)
    if not parity.ok:return None,parity,None,DeltaStats()
    s,stats=_delta_solve(graph,q,budget-parity.work,mode)
    return q,parity,s,stats


def qualified_k3_support_delta(world,view,verification_budget,*,owner:str,total_budget:int,mode='delta_pruned')->DeltaQueryResult:
    from .extraction import verify_current_view
    return _qualified_delta(world,view,verification_budget,owner,total_budget,mode,verify_current_view)


def _qualified_delta(world,view,vb,owner,total_budget,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    v=None;graph_work=group_work=runs=0;parity=None;q=None;count=None;search=None;stats=DeltaStats()
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason):
        r=RunQueryResult(owner,gen,scope,sv,status,reason,mode,v,graph_work,0,group_work,parity,
                         q if parity and parity.ok else None,count,search,0,0,runs,total_budget)
        return DeltaQueryResult(r,stats)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    group_work=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-ENTRY-v.work_units
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
    rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
    if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
    graph=rep.graph;remaining-=graph_work;m=_Meter(remaining,graph.size)
    try:
        _pin(world,owner,gen,scope,sv,m);groups,labels=_groups_from_view(graph,view,m);q,runs=_make_run_quotient(graph,groups,labels,m);group_work=ENTRY+m.work
    except _Budget:group_work=ENTRY+m.work;return finish('budget_exhausted','run_constructor_budget')
    except _Refuse as e:group_work=ENTRY+m.work;return finish('refused',str(e))
    remaining-=m.work;parity=_audit_actual_run(world,view,owner,graph,q,remaining)
    if not parity.ok:return finish(parity.status,parity.reason)
    if parity.runs!=runs:return finish('refused','run_layout_mismatch')
    remaining-=parity.work
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    count,stats=_delta_solve(graph,q,remaining-8,mode)
    if not count.ok:return finish(count.status,count.reason)
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,gen,scope,sv,fm)
    except _Refuse as e:
        group_work+=fm.work;count=replace(count,status='refused',reason=str(e),search=None,counts=())
        return finish('refused',str(e))
    group_work+=fm.work;search=count.search
    return finish('verified','k3_delta_support_hypothesis')
