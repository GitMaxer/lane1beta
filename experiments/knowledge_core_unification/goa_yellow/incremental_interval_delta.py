"""Internal delta-verified branch partition continuation, full final audit.

The producer proposes only a local operation on the verifier-owned state.
The internal verifier independently derives every committed descendant from
the exact same current graph and prior immutable verified partition. It does
not accept caller-supplied state, bounds, flags or certificates. Every
intermediate interval is delta-qualified; equality/final handoff requires
fresh full independent audit of entire branch tree and color cover.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import heapq,math
try:
    from .incremental_interval import (IncrementalIntervalSearch,IntervalState,IntervalStateAudit,Leaf,_Mutable,
                                      _key,reserve_shape,audit_interval_state,MAX_SPLITS)
    from .hybrid_clique import _Work,_Cutoff
    from .extraction import GraphView,ExtractionBudget,verify_current_view
    from .fact_compatibility import fact_graph
    from .operators import MAX_VERTICES
    from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
except ImportError:
    from incremental_interval import (IncrementalIntervalSearch,IntervalState,IntervalStateAudit,Leaf,_Mutable,
                                      _key,reserve_shape,audit_interval_state,MAX_SPLITS)
    from anytime_snapshot.hybrid_clique import _Work,_Cutoff
    from anytime_snapshot.extraction import GraphView,ExtractionBudget,verify_current_view
    from anytime_snapshot.fact_compatibility import fact_graph
    from anytime_snapshot.operators import MAX_VERTICES
    from anytime_snapshot.hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current

@dataclass(frozen=True)
class DeltaIntervalStep:
    state:IntervalState|None
    audit:IntervalStateAudit|None
    work:int
    total_work:int
    solver_work:int
    delta_verify_work:int
    full_audit_work:int
    status:str
    events:int
    new_splits:int
    final_verified:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def ok(self):return self.state is not None and self.audit is not None and self.audit.ok
    @property
    def lower(self):return self.audit.lower if self.ok else None
    @property
    def upper(self):return self.audit.upper if self.ok else None

class _Reject(Exception):pass

def _material(words,shape):
    return 6+3*words+shape[2]+shape[5]+shape[6]+shape[7]

class _DeltaVerifier:
    """Private transactional verifier; solver never writes proof state."""
    def __init__(self,graph,state,colored,work,final,total_remaining=None):
        self.g=graph;self.s=_Mutable(state,colored);self.m=work;self.final=final;self.total_remaining=total_remaining
        self.delta=0;self.events=0
    def reserve(self,shape):
        if self.final:return reserve_shape(self.m.words,*shape)
        return _material(self.m.words,shape)+4 # final owner pin, no full audit yet
    def future_final(self,shape):
        if self.total_remaining is None or self.final:return 0
        # Reserve a later full audit plus old-solver thaw, identity and shape
        # work. All remaining cumulative cap must be offered to final caller.
        return reserve_shape(self.m.words,*shape)+4+shape[2]+shape[5]+shape[6]+shape[7]+4+3+5*self.m.words
    def pay(self,scalar,bitops,shape):
        w=self.m.words;cost=scalar+w*bitops
        # Shape/operation proposal cost is separately paid. No uncharged
        # descendant calculation/queue mutation before prospective reserve.
        prospective=self.m.used+3+3*w+cost+self.reserve(shape)
        if prospective>self.m.budget:raise _Cutoff
        if self.total_remaining is not None and prospective+self.future_final(shape)>self.total_remaining:raise _Cutoff
        self.m.pay(3,3);self.m.pay(scalar,bitops);self.delta+=cost;self.events+=1
    def apply(self,event,v=None):
        s=self.s;g=self.g;sh=s.shape()
        # Independent event validation against previously verified state.
        # Only allowed operations; no producer-supplied child masks/bounds.
        if event=='greedy_done':
            if s.phase!='greedy' or s.gc:raise _Reject('greedy_phase')
            self.pay(2,1,sh);s.phase='color';return
        if event=='greedy_add':
            if s.phase!='greedy' or type(v) is not int or not 0<=v<g.size:raise _Reject('greedy_shape')
            bit=1<<v
            if not s.gc&bit or g.rows[v]&s.greedy!=s.greedy:raise _Reject('greedy_candidate')
            sh[0]+=1
            if sh[0]>s.best.bit_count():sh[1]=0
            self.pay(4,7,sh)
            s.greedy|=bit;s.gc&=g.rows[v]
            if s.greedy.bit_count()>s.best.bit_count():s.best=s.greedy
            return
        if event=='color_finish':
            if s.phase!='color' or not s.current or s.available:raise _Reject('color_finish')
            if s.current.bit_count()>=2:sh[2]+=1;sh[3]+=sh[4]
            sh[4]=0;self.pay(3,2,sh)
            if s.current.bit_count()>=2:s.classes.append(s.current);s.color_vertices+=s.current.bit_count()
            else:s.singletons|=s.current
            s.current=0;return
        if event=='color_add':
            if s.phase!='color' or type(v) is not int or not 0<=v<g.size:raise _Reject('color_shape')
            bit=1<<v;available=s.available if s.current else s.uncovered
            if not available&bit or not s.uncovered&bit or s.current&g.rows[v]:raise _Reject('color_candidate')
            sh[4]+=1;self.pay(4,10,sh)
            s.current|=bit;s.uncovered^=bit;s.available=available&~bit&~g.rows[v]
            return
        if event=='branch_init':
            if s.phase!='color' or s.gc or s.current or s.uncovered or s.available or s.leaves or s.splits or s.queue:
                raise _Reject('branch_init')
            sh[6]=1;sh[7]=1
            self.pay(7+len(s.classes),6+len(s.classes),sh)
            # Independent verified full color partition restriction.
            upper=s.singletons.bit_count()
            for cls in s.classes:upper+=bool(cls)
            leaf=Leaf(0,0,g.all_vertices,upper);s.leaves[0]=leaf
            s.queue=[_key(leaf)] if upper>s.best.bit_count() else []
            s.phase='branch';return
        if event=='split':
            if s.phase!='branch' or not s.queue or len(s.splits)>=MAX_SPLITS:raise _Reject('split_phase')
            item=s.queue[0];parent=s.leaves.get(item[2])
            if parent is None or item!=_key(parent) or parent.upper<=s.best.bit_count():raise _Reject('split_frontier')
            if type(v) is not int or not 0<=v<g.size:raise _Reject('split_vertex')
            bit=1<<v
            if not parent.candidates&bit or g.rows[v]&parent.chosen!=parent.chosen:raise _Reject('split_compatibility')
            chosen=parent.chosen|bit
            if chosen.bit_count()>s.best.bit_count():sh[1]=chosen.bit_count()
            sh[5]+=1;sh[6]+=1;sh[7]+=1
            heapcost=4*max(1,math.ceil(math.log2(len(s.queue)+3)))+6
            self.pay(heapcost+12+2*len(s.classes),16+2*len(s.classes),sh)
            # Exact exhaustive partition; verifier itself derives both children.
            p=parent.candidates^bit
            heapq.heappop(s.queue);del s.leaves[parent.id]
            idx=len(s.splits);s.splits.append((parent.id,v))
            if chosen.bit_count()>s.best.bit_count():s.best=chosen
            for ident,r,candidates in ((2*idx+1,chosen,p&g.rows[v]),(2*idx+2,parent.chosen,p)):
                upper=r.bit_count()+(candidates&s.singletons).bit_count()
                for cls in s.classes:upper+=bool(candidates&cls)
                child=Leaf(ident,r,candidates,upper);s.leaves[ident]=child
                if upper>s.best.bit_count():heapq.heappush(s.queue,_key(child))
            return
        raise _Reject('unknown_internal_event')

_ISSUER=object()

class DeltaIntervalSearch(IncrementalIntervalSearch):
    """Same graph/current owner contract, internal checked delta state only."""
    def __init__(self,issuer,binding,world,fg,*,token,total_budget):
        if issuer is not _ISSUER:raise ValueError('use current-view session issuer')
        super().__init__(binding,world,fg,token=token,total_budget=total_budget)
        self._base_verified=False;self._published_final=False
    def advance(self,world,*,token,budget):
        return self._run(world,self._fg,token,budget,False,False)
    def advance_final(self,world,*,token,budget):
        """Explicit final request; reserve fresh full independent audit."""
        return self._run(world,self._fg,token,budget,True,False)
    def _full(self,world,token,budget):
        # First or final stage needs one full independent audit anyway. Use
        # strong existing producer + full verifier, no redundant delta checks.
        r=super().advance(world,self._fg,token=token,budget=budget)
        if r.ok and r.audit_work>0:
            self._base_verified=True;self._published_final=True
        return DeltaIntervalStep(r.state,r.audit,r.work,r.total_work,r.solver_work,0,r.audit_work,
                                 r.status,0,r.new_splits,self._published_final if r.ok else False)
    def advance_hybrid(self,world,*,token,budget):
        # First stage full independent verification; middle stages only
        # internal verified delta, with total-cumulative final audit escrow.
        if not self._base_verified:return self._full(world,token,budget)
        return self._run(world,self._fg,token,budget,False,True)
    def advance_final_hybrid(self,world,*,token,budget):
        return self._full(world,token,budget)
    def _run(self,world,fg,token,budget,final,protect_final):
        if type(budget) is not int or budget<0:raise ValueError('incremental cap')
        cap=min(budget,self._cap-self._used);g=self._graph;m=_Work(cap,g.size)
        full_work=delta_work=events=0;split0=len(self._state.splits)
        def done(status,state=None,audit=None,verified=False):
            self._used+=m.used
            assert self._used<=self._cap and full_work+delta_work<=m.used
            return DeltaIntervalStep(state,audit,m.used,self._used,m.used-full_work-delta_work,
                    delta_work,full_work,status,events,
                    len(state.splits)-split0 if state and len(state.splits)>=split0 else 0,verified)
        try:m.pay(4)
        except _Cutoff:return done('no_work')
        if not self._identity(world,fg,token):return done('refused_owner')
        # Initial trivial interval is independently audited once, not assumed
        # from a caller boolean. On insufficient cap nothing qualifies.
        if not self._base_verified:
            a=audit_interval_state(g,self._state,m.budget-m.used)
            m.pay(a.work);full_work+=a.work
            if not a.ok:return done('no_audited_interval')
            self._base_verified=True;self._last=self._state;self._audit=a
            self._published_final=self._state.lower==self._state.upper
        old=self._state
        try:m.pay(3,5)
        except _Cutoff:return done('retained_previous',self._last,self._audit,self._published_final)
        colored=g.size-old.singletons.bit_count()-old.uncovered.bit_count()-old.current.bit_count()
        sh=[old.greedy.bit_count(),0 if old.best==old.greedy else old.best.bit_count(),
            len(old.classes),colored,old.current.bit_count(),len(old.splits),len(old.leaves),len(old.queue)]
        # Final exact claims use mandatory full independent verification.
        final=final or old.lower==old.upper
        reserve=reserve_shape(m.words,*sh) if final else _material(m.words,sh)+4
        clone=4+sh[2]+sh[5]+sh[6]+sh[7]
        if m.used+clone+reserve>m.budget:
            return done('final_audit_budget' if final else 'retained_previous',self._last,self._audit,self._published_final)
        m.pay(clone)
        verifier=_DeltaVerifier(g,old,colored,m,final,self._cap-self._used if protect_final else None);s=verifier.s
        if protect_final and m.used+reserve+verifier.future_final(sh)>self._cap-self._used:
            return done('retained_previous',self._last,self._audit,self._published_final)
        try:
            while not s.exact():
                # Untrusted choice layer proposes just legal operation/vertex.
                # All state writes only via internal independent verifier.
                if s.phase=='greedy':
                    if not s.gc:verifier.apply('greedy_done')
                    else:verifier.apply('greedy_add',(s.gc&-s.gc).bit_length()-1)
                elif s.phase=='color':
                    if s.current and not s.available:verifier.apply('color_finish')
                    elif not s.current and not s.uncovered:verifier.apply('branch_init')
                    else:
                        p=s.available if s.current else s.uncovered
                        verifier.apply('color_add',(p&-p).bit_length()-1)
                else:
                    if not s.queue or len(s.splits)>=MAX_SPLITS:break
                    leaf=s.leaves[s.queue[0][2]]
                    if not leaf.candidates:raise _Reject('bad_proposal')
                    verifier.apply('split',(leaf.candidates&-leaf.candidates).bit_length()-1)
        except _Cutoff:pass
        except _Reject:
            self._closed=True;delta_work=verifier.delta;events=verifier.events
            return done('refused_delta')
        delta_work=verifier.delta;events=verifier.events
        sh=s.shape();m.pay(_material(m.words,sh));new=s.snapshot()
        # Verifier-maintained active heap gives independent global upper
        # by induction; compare with paid live-leaf materialization.
        if s.phase=='branch':
            expected=max(s.best.bit_count(),-s.queue[0][0] if s.queue else 0)
            if new.upper!=expected:
                self._closed=True;return done('refused_partition')
        # A non-final interval is independently qualified by verified deltas.
        # Exact equality never issued without full independent final audit.
        must_final=final or new.lower==new.upper
        audit=None
        if must_final:
            if m.budget-m.used>=4:
                audit=audit_interval_state(g,new,m.budget-m.used-4)
                m.pay(audit.work);full_work+=audit.work
            if audit is not None and not audit.ok and audit.reason!='audit_budget':
                self._closed=True;return done('refused_full_audit')
            if audit is None or not audit.ok:
                # The internal state is delta-verified; do NOT expose equality
                # or a final claim. Save it for a later solvent full audit.
                if m.budget-m.used>=4:
                    m.pay(4)
                    if not self._identity(world,fg,token):return done('refused_owner')
                else:return done('final_audit_budget',self._last,self._audit,self._published_final)
                self._state=new
                return done('final_audit_budget',self._last,self._audit,self._published_final)
        else:
            audit=IntervalStateAudit(True,delta_work,new.lower,new.upper,'internal_verified_delta')
        m.pay(4)
        if not self._identity(world,fg,token):return done('refused_owner')
        self._state=new;self._last=new;self._audit=audit;self._published_final=must_final
        return done('exact' if new.lower==new.upper else 'final_audited_interval' if must_final else 'delta_verified_interval',
                    new,audit,must_final)

@dataclass(frozen=True)
class DeltaIntervalIssue:
    session:DeltaIntervalSearch|None
    status:str
    verification_work:int
    pair_work:int
    build_work:int
    identity_work:int
    budget:int
    @property
    def work_units(self):return self.verification_work+self.pair_work+self.build_work+self.identity_work

def issue_delta_interval(binding,world,view,*,owner,token,verification_budget,total_budget):
    """Public entry: independently verify actual current closed view, then
    internally build metered fact graph. No caller-supplied FactGraph accepted.

    Completeness is relative to the supplied bounded current view/roles,
    not all HKB or intended real-world truth. Total cap covers verification,
    pair classification, graph construction and remaining session search.
    """
    if type(total_budget) is not int or total_budget<0 or not isinstance(verification_budget,ExtractionBudget) or token is None:
        raise ValueError('explicit current-view verification and total budget')
    vw=pw=bw=iw=0
    def finish(session,status):
        out=DeltaIntervalIssue(session,status,vw,pw,bw,iw,total_budget)
        assert out.work_units<=total_budget
        return out
    if total_budget<4:return finish(None,'identity_budget')
    iw=4
    if (not isinstance(binding,HKBReadBinding) or binding.source_sha256!=PINNED_CORE_SHA256
        or type(world) is not binding.map_type or not _binding_current(binding)
        or type(view) is not GraphView or not view.complete or view.owner!=owner
        or view.generation!=world.version or view.scope_version!=world.scope_versions.get(view.context,'')):
        return finish(None,'unbound_or_incomplete_current_view')
    check=verify_current_view(world,view,replace(verification_budget,max_work_units=min(
        verification_budget.max_work_units,total_budget-iw)),owner=owner)
    vw=check.work_units
    if not check.ok:return finish(None,'view_'+check.reason)
    # Caller cannot omit rows in a current closed slot: verifier above checks
    # every slot against actual owner Map and all declared reachable slots.
    n=len(view.edges)
    if n>MAX_VERTICES:return finish(None,'graph_shape_bound')
    needed=n+n*(n-1)//2
    if needed+n>total_budget-iw-vw:return finish(None,'pair_budget')
    iw+=n # bounded current edge-ID materialization
    fg=fact_graph(world,scope=view.context,version=view.generation,scope_version=view.scope_version,
                  keys=tuple(e.id for e in view.edges),budget=needed,
                  build_budget=total_budget-iw-vw-needed,constructor='selected')
    pw=fg.work;bw=fg.build_receipt.work if fg.build_receipt else 0
    if not fg.complete or fg.graph is None or fg.build_receipt is None or not fg.build_receipt.ok:
        return finish(None,'graph_build_budget_or_refusal')
    # Explicit same-call origin, no authenticity claim for arbitrary digests.
    session=DeltaIntervalSearch(_ISSUER,binding,world,fg,token=token,total_budget=total_budget-iw-vw-pw-bw)
    return finish(session,'issued_current_verified_graph')

def _issue_trusted_current_graph(binding,world,fg,*,token,total_budget):
    """Private integration/benchmark seam only: caller has just independently
    qualified and internally constructed this exact current graph. This does
    not authenticate a caller-provided FactGraph or digest."""
    return DeltaIntervalSearch(_ISSUER,binding,world,fg,token=token,total_budget=total_budget)
