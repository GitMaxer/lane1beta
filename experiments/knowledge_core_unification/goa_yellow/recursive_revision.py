"""Query-local recursive revision research: current re-grounding, no cache.

Old proof may be supplied as a bounded structural hint only. Re-grounded
links require current observations and accepted current parent ranks. A
candidate epoch rebind is not a proof until independent full current
verification validates all relevant slots, law alternatives and closure.
No automatic Map revision, persistent memo or HKB write.
"""
from collections import deque
from dataclasses import dataclass,replace
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Receipt,MAX_WORK
from .regular_recursive import (_Regular,RegularResult,ProductState,ProductLink,
                                RegularValue,ObservedHop,certified_regular_read,verify_regular)
from .left_regular import (_Left,LeftResult,LeftState,LeftLink,LeftValue,
                           certified_left_regular_read,verify_left_regular)

@dataclass(frozen=True)
class RevisionRead:
    status:str
    reason:str
    mode:str
    result:object|None
    work:int
    read_work:int
    verification_work:int
    hint_work:int
    attempted_rebind:bool
    accepted_rebind:bool
    hint_examined:int
    hint_accepted:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _HintInvalid(Exception):pass

class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Stop('work_limit')
        self.work+=n

def _eligible(old,pin,query,typ,budget):
    return (type(old) is typ and old.complete and not old.execution_permitted and not old.write_permitted and old.query==query and
            old.pin.owner==pin.owner and old.pin.context==pin.context and type(old.tree) is tuple and type(old.values) is tuple and len(old.tree)+len(old.values)<=budget.max_values)

def _current_candidate(old,pin,m):
    """Metered syntactic candidate only; never independently authorizes read."""
    def rs(values):
        if type(values) is not tuple:raise _HintInvalid
        m.charge(len(values))
        if any(type(r) is not Receipt for r in values):raise _HintInvalid
        return tuple(replace(r,version=pin.generation,scope_version=pin.scope_version) for r in values)
    def hop(h):
        if type(h) is not ObservedHop:raise _HintInvalid
        m.charge();return replace(h,receipts=rs(h.receipts))
    def hops(hs):
        if type(hs) is not tuple or len(hs)>4:raise _HintInvalid
        m.charge(len(hs));return tuple(hop(h) for h in hs)
    def guard(g):return None if g is None else hop(g)
    links=[];values=[];m.charge(len(old.productions)+len(old.missing_guards))
    if type(old) is LeftResult:
        m.charge(len(old.active_roles))
        for l in old.tree:
            if type(l) is not LeftLink:raise _HintInvalid
            m.charge();links.append(replace(l,hops=hops(l.hops),guard=guard(l.guard),observed_receipts=rs(l.observed_receipts)))
        for v in old.values:
            if type(v) is not LeftValue:raise _HintInvalid
            m.charge();values.append(v)
        return replace(old,pin=pin,tree=tuple(links),values=tuple(values),reason='rebound_candidate_requires_current_certificate',work=m.work,rows=0,slots=0,states=0,prefix_hits=0,continuation_hits=0)
    if type(old) is RegularResult:
        for l in old.tree:
            if type(l) is not ProductLink:raise _HintInvalid
            m.charge();links.append(replace(l,hops=hops(l.hops),guard=guard(l.guard)))
        for v in old.values:
            if type(v) is not RegularValue:raise _HintInvalid
            m.charge();values.append(replace(v,hops=hops(v.hops),guard=guard(v.guard),observed_receipts=rs(v.observed_receipts)))
        return replace(old,pin=pin,tree=tuple(links),values=tuple(values),reason='rebound_candidate_requires_current_certificate',work=m.work,rows=0,slots=0,states=0)
    raise _HintInvalid

class _Hints:
    def current_hops(self,start,roles,hops):
        if type(hops) is not tuple or len(hops)!=len(roles):return None
        current=start;out=[]
        for p,h in zip(roles,hops):
            self.state()
            if type(h) is not ObservedHop or h.subject!=current or h.predicate!=p or type(h.object) is not str:return None
            rs=self.read(current,p).get(h.object)
            if not rs:return None
            out.append(ObservedHop(current,p,h.object,rs));current=h.object
        return current,tuple(out)

class _RepairLeft(_Hints,_Left):
    def __init__(self,*args,old=None,**kw):super().__init__(*args,**kw);self.old=old;self.hint_examined=self.hint_accepted=0
    def evaluate(self):
        self.demand_roles();todo=deque();a=self.q.subject
        # First discard all old claims. Re-read all current actual seeds and
        # terminal alternatives. An old cycle cannot create a new root.
        for h in self.active_roles:
            for v,rs in self.read(a,h).items():
                self.state();x=LeftState(h,v);self.add_link(LeftLink(x,None,0,observed_receipts=rs));todo.append(x)
        for h in self.active_roles:
            for p in self.active[h]:
                if p.lead is not None:continue
                for v,hops in self.paths(a,p.suffix).items():
                    self.state();x=LeftState(h,v)
                    if x not in self.tree:self.add_link(LeftLink(x,None,1,p.key,hops,self.guards[p.key]));todo.append(x)
        if self.old is not None:
            byid={p.key:p for ls in self.active.values() for p in ls};self.charge(len(byid))
            for l in self.old.tree:
                self.state();self.hint_examined+=1
                if (type(l) is not LeftLink or type(l.state) is not LeftState or type(l.state.object) is not str or type(l.state.predicate) is not str or type(l.parent) is not LeftState or type(l.parent.object) is not str or type(l.parent.predicate) is not str or type(l.production) is not str or l.state in self.tree or l.parent not in self.tree):continue
                p=byid.get(l.production)
                if p is None or p.lead!=l.parent.predicate or p.head!=l.state.predicate:continue
                parent=self.tree[l.parent];rank=parent.rank+1
                if rank>self.b.max_rank:continue
                checked=self.current_hops(l.parent.object,p.suffix,l.hops)
                if checked is None or checked[0]!=l.state.object:continue
                self.add_link(LeftLink(l.state,l.parent,rank,p.key,checked[1],self.guards[p.key]));todo.append(l.state);self.hint_accepted+=1
        # Current full closure, including all invalidated/novel alternatives.
        self.global_propagation(todo)
        for x,l in self.tree.items():
            self.state()
            if x.predicate==self.q.predicate:
                if len(self.tree)+len(self.out)>=self.b.max_values:raise _Stop('output_limit')
                self.out[x.object]=LeftValue(x.object,'observed' if l.rank==0 else 'conditional_law',l.rank)

class _RepairRight(_Hints,_Regular):
    def __init__(self,*args,old=None,**kw):super().__init__(*args,**kw);self.old=old;self.hint_examined=self.hint_accepted=0
    def evaluate(self):
        root=ProductState(self.q.subject,self.q.predicate);self.add_link(ProductLink(root,None,0));todo=deque([root])
        if self.old is not None:
            byid={p.key:p for p in self.productions};self.charge(len(byid))
            for l in self.old.tree:
                self.state();self.hint_examined+=1
                if (type(l) is not ProductLink or type(l.state) is not ProductState or type(l.state.subject) is not str or type(l.state.predicate) is not str or type(l.parent) is not ProductState or type(l.parent.subject) is not str or type(l.parent.predicate) is not str or type(l.production) is not str or l.state in self.tree or l.parent not in self.tree):continue
                p=byid.get(l.production)
                if p is None or p.head!=l.parent.predicate or p.tail!=l.state.predicate:continue
                parent=self.tree[l.parent];depth=parent.depth+1
                if depth>self.b.max_rank:continue
                active,g=self.guard(l.parent.subject,p)
                if not active:continue
                checked=self.current_hops(l.parent.subject,p.prefix,l.hops)
                if checked is None or checked[0]!=l.state.subject:continue
                self.add_link(ProductLink(l.state,l.parent,depth,p.key,checked[1],g));todo.append(l.state);self.hint_accepted+=1
        # Old output values are never used. Current accepting seeds and all
        # current transitions are evaluated even for re-grounded states.
        while todo:
            x=todo.popleft();self.state();depth=self.tree[x].depth
            for v,rs in self.read(x.subject,x.predicate).items():
                self.state()
                if v not in self.out:self.add_value(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            for p in self.by[x.predicate]:
                active,g=self.guard(x.subject,p)
                if not active:continue
                for v,hops in self.paths(x.subject,p.prefix).items():
                    self.state()
                    if p.tail is None:
                        if v not in self.out:self.add_value(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                    else:
                        dest=ProductState(v,p.tail)
                        if dest not in self.tree:self.add_link(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)

_TERMINAL={'stale_law','stale_snapshot','observed_functional_conflict','functional_derived_role_unqualified','actual_pinned_HKB_required','stale_or_invalid_catalog_pin','catalog_cardinality_mismatch','catalog_digest_mismatch'}

def revised_recursive_read(binding,world,pin,query,laws,previous,*,orientation,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),mode='scope_gate'):
    """Rebind+independent verifier or current seeded repair, strictly pooled.

    `scope_gate`: only attempt rebind when exact scope+catalog pin unchanged.
    `rebind_then_cold`: also attempt on changed scope; fallback on proof mismatch.
    `repair`: old structural links re-grounded from current seeds/root, then
    full current closure and independent verifier. No stale/conflict fallback.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or orientation not in ('left','right') or mode not in ('scope_gate','rebind_then_cold','repair'):raise ValueError('invalid revision policy')
    typ=LeftResult if orientation=='left' else RegularResult;cold=certified_left_regular_read if orientation=='left' else certified_regular_read;vf=verify_left_regular if orientation=='left' else verify_regular
    m=_Meter(min(total_work_units,budget.max_work_units));attempted=False;accepted=False;verify_work=0
    try:m.charge();eligible=_eligible(previous,pin,query,typ,budget)
    except (_Stop,AttributeError,TypeError):eligible=False
    if total_work_units==0:return RevisionRead('hypothesis','work_limit',mode,None,0,0,0,0,False,False,0,0,False)
    if mode!='repair' and eligible and previous.pin.catalog_digest==pin.catalog_digest and previous.pin.law_count==pin.law_count and (mode=='rebind_then_cold' or previous.pin.scope_version==pin.scope_version):
        attempted=True
        try:candidate=_current_candidate(previous,pin,m)
        except (_Stop,_HintInvalid,TypeError,AttributeError):candidate=None
        if candidate is not None:
            v=vf(binding,world,laws,candidate,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-m.work,budget.max_work_units)),catalog_budget=catalog_budget);verify_work=v.work
            if v.ok:
                accepted=True;return RevisionRead(candidate.status,v.reason,mode,replace(candidate,reason='current_rebound_and_independently_certified'),m.work+verify_work,0,verify_work,m.work,attempted,accepted,0,0,True)
            if v.reason in _TERMINAL:return RevisionRead('refused',v.reason,mode,None,m.work+verify_work,0,verify_work,m.work,attempted,False,0,0,False)
            if v.reason in ('work_limit','catalog_work_limit'):return RevisionRead('hypothesis',v.reason,mode,None,m.work+verify_work,0,verify_work,m.work,attempted,False,0,0,False)
    remaining=total_work_units-m.work-verify_work
    if mode=='repair':
        rb=replace(budget,max_work_units=min(remaining,budget.max_work_units));cls=_RepairLeft if orientation=='left' else _RepairRight
        kw={'old':previous if eligible else None}
        if orientation=='left':kw['global_suffix']=True
        engine=cls(binding,world,pin,query,laws,rb,catalog_budget,**kw);r=engine.run()
        if not r.complete:return RevisionRead(r.status,r.reason,mode,None,m.work+r.work, r.work,0,m.work,False,False,engine.hint_examined,engine.hint_accepted,False)
        v=vf(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(remaining-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
        return RevisionRead(r.status if v.ok else 'hypothesis',v.reason,mode,r if v.ok else None,m.work+r.work+v.work,r.work,v.work,m.work,False,False,engine.hint_examined,engine.hint_accepted,v.ok)
    kw={'global_suffix':True} if orientation=='left' else {}
    r=cold(binding,world,pin,query,laws,total_work_units=remaining,budget=budget,catalog_budget=catalog_budget,**kw)
    return RevisionRead(r.status,r.reason,mode,r.result,m.work+verify_work+r.work,r.read_work,verify_work+r.verification_work,m.work,attempted,False,0,0,r.complete)
