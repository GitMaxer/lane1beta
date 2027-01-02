"""Resumable exact right-linear product automaton on one current HKB Map.

Additive same-call/session runner; original _Regular grammar, shape limits,
proof records and independent verify_regular are unchanged. Generator
suspends BEFORE a charged operation and retains only private local frontier,
slot cursor/path and output builder. No external state, partial qualified
values, cross-generation reuse, write or execution permission.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import deque
try:
    from .regular_recursive import (_Regular,_Ineligible,ProductState,ProductLink,RegularValue,ObservedHop,
                                     RegularResult,verify_regular)
    from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
    from .law_catalog import CatalogBudget,CatalogPin
    from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
    from .proofs import Query,Receipt,MAX_WORK
    from .extraction import _edge
except ImportError:
    from recursive_snapshot.regular_recursive import (_Regular,_Ineligible,ProductState,ProductLink,RegularValue,ObservedHop,
                                     RegularResult,verify_regular)
    from recursive_snapshot.recursive_reasoning import RecursiveBudget,_Stop,_Refuse
    from recursive_snapshot.law_catalog import CatalogBudget,CatalogPin
    from recursive_snapshot.hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
    from recursive_snapshot.proofs import Query,Receipt,MAX_WORK
    from recursive_snapshot.extraction import _edge

@dataclass(frozen=True)
class RightContinuationStep:
    status:str
    reason:str
    result:RegularResult|None
    read_work:int
    verification_work:int
    controller_work:int
    total_work:int
    stage_work:int
    complete:bool
    ready_for_final:bool
    states:int
    slots:int
    rows:int
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class RightContinuationIssue:
    session:object|None
    status:str
    reason:str
    work:int
    read_work:int
    controller_work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False

class _ResumableRegular(_Regular):
    """Same exact regular evaluation/charge schedule, suspended at paid
    operations. Do not call inherited run/evaluate after generator issuance."""
    @staticmethod
    def pay(n=1):
        # Driver charges this exact item before generator resumes. Local
        # grouping/iterator state remains suspended on a stage cap.
        yield n
    def gstate(self,n=1):
        yield from self.pay(n)
        if n>self.b.max_states-self.states:raise _Stop('state_limit')
        self.states+=n
    def gread(self,a,p):
        yield from self.pay();key=a,p
        if key in self.slots:return self.slots[key]
        if len(self.slots)>=self.b.max_demands:raise _Stop('slot_limit')
        role=self.engine.role(p)
        if self.world.entities.get(a)!=role.domain:raise _Refuse('slot_type')
        yield from self.pay();rows=self.world.lookup(self.pin.context,a,p)
        if type(rows) is not tuple:raise _Refuse('invalid_lookup')
        if len(rows)>self.b.max_rows-self.rows:raise _Stop('row_limit')
        # Whole immutable slot tuple retained privately; charge all rows
        # before materializing any receipt. Never expose a partial group.
        yield from self.pay(len(rows));group={}
        for row in rows:
            self.engine.require_fact(row)
            ed=_edge(self.world,row,a,p,self.pin.context,self.pin.scope_version,role)
            group.setdefault(ed.object,[]).append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
        self.rows+=len(rows)
        if role.functional and len(group)>1:raise _Refuse('observed_functional_conflict')
        yield from self.pay(len(group));data={v:tuple(rs) for v,rs in group.items()};self.slots[key]=data;return data
    def gguard(self,a,p):
        yield from self.gstate(1+len(p.prefix)+int(p.tail is not None)+int(p.guard is not None));self.world.check(self.actual_laws[p.key],a)
        if p.guard is None:return True,None
        gp,gv=p.guard;vs=yield from self.gread(a,gp)
        if not vs:self.missing.add((a,gp))
        if gv not in vs:return False,None
        return True,ObservedHop(a,gp,gv,vs[gv])
    def gpaths(self,a,prefix):
        front={a:()}
        for pred in prefix:
            nxt={}
            for u,path in front.items():
                values=yield from self.gread(u,pred)
                for v,rs in values.items():
                    yield from self.gstate()
                    if v not in nxt:
                        if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                        yield from self.pay(len(path)+1);nxt[v]=path+(ObservedHop(u,pred,v,rs),)
            front=nxt
            if not front:break
        return front
    def glink(self,l):
        yield from self.gstate(1+len(l.hops)+sum(len(h.receipts) for h in l.hops)+(len(l.guard.receipts)+1 if l.guard else 0))
        if len(self.tree)+len(self.out)>=self.b.max_values or l.depth>self.b.max_rank:raise _Stop('product_or_rank_limit')
        self.tree[l.state]=l
    def gvalue(self,v):
        yield from self.gstate(1+len(v.hops)+sum(len(h.receipts) for h in v.hops)+len(v.observed_receipts)+(len(v.guard.receipts)+1 if v.guard else 0))
        if len(self.tree)+len(self.out)>=self.b.max_values or v.rank>self.b.max_rank:raise _Stop('output_or_rank_limit')
        self.out[v.object]=v
    def evaluate_resumable(self):
        root=ProductState(self.q.subject,self.q.predicate);yield from self.glink(ProductLink(root,None,0));todo=deque([root])
        while todo:
            x=todo.popleft();yield from self.gstate();depth=self.tree[x].depth
            values=yield from self.gread(x.subject,x.predicate)
            for v,rs in values.items():
                yield from self.gstate()
                if v not in self.out:
                    yield from self.gvalue(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            for p in self.by[x.predicate]:
                active,g=yield from self.gguard(x.subject,p)
                if not active:continue
                paths=yield from self.gpaths(x.subject,p.prefix)
                for v,hops in paths.items():
                    yield from self.gstate()
                    if p.tail is None:
                        if v not in self.out:yield from self.gvalue(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                    else:
                        dest=ProductState(v,p.tail)
                        if dest not in self.tree:
                            yield from self.glink(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)
        yield from self.pay(len(self.out)*(1+len(self.out).bit_length())+len(self.tree)+len(self.missing)*(1+len(self.missing).bit_length()))
        tree=tuple(self.tree.values());values=tuple(self.out[v] for v in sorted(self.out))
        status='unknown' if not values else 'fact' if all(v.status=='observed' for v in values) else 'conditional_derived'
        return RegularResult(status,'exact_typed_right_linear_product_closure',self.q,self.pin,self.productions,tree,values,
                             tuple(sorted(self.missing)),self.engine.work,self.rows,len(self.slots),self.states,True)

_ISSUER=object()

class RightRecursiveContinuation:
    """Private same-call initialized session. No caller-supplied engine/state."""
    def __init__(self,issuer,regular,binding,world,pin,query,laws,token,total,reserve,controller,budget,cb):
        if issuer is not _ISSUER:raise ValueError('use exact current admission issuer')
        self._r=regular;self._binding=binding;self._world=world;self._pin=pin;self._q=query;self._laws=laws;self._token=token
        self._stamp=(pin.owner,pin.context,pin.generation,pin.scope_version,pin.catalog_digest,pin.law_count,pin.source_sha256,query.subject,query.predicate,query.object)
        self._cap=total;self._reserve=reserve;self._controller=controller;self._verify=0;self._budget=budget;self._cb=cb
        self._generator=regular.evaluate_resumable();self._pending=None;self._ready=None;self._closed=False;self._terminal=None
    def _work(self):return self._r.engine.work+self._controller+self._verify
    def _identity(self,world,token):
        if self._closed or token is not self._token:return False
        p=self._pin;b=self._binding
        now=(p.owner,p.context,p.generation,p.scope_version,p.catalog_digest,p.law_count,p.source_sha256,self._q.subject,self._q.predicate,self._q.object)
        if (world is not self._world or b.source_sha256!=PINNED_CORE_SHA256 or type(world) is not b.map_type or not _binding_current(b)
            or now!=self._stamp or world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version
            or self._r.engine.laws is not self._laws or self._r.q is not self._q or self._r.pin is not p):
            self._closed=True;return False
        return True
    def advance(self,world,*,token,budget):
        return self._step(world,token,budget,False)
    def advance_final(self,world,*,token,budget):
        return self._step(world,token,budget,True)
    def _step(self,world,token,budget,final):
        if type(budget) is not int or budget<0:raise ValueError('explicit incremental cap')
        before=self._work();limit=min(budget,self._cap-before)
        def finish(status,reason,result=None,complete=False):
            total=self._work();assert total<=self._cap and total-before<=limit
            return RightContinuationStep(status,reason,result,self._r.engine.work,self._verify,self._controller,
                 total,total-before,complete,self._ready is not None,self._r.states,len(self._r.slots),self._r.rows)
        if not final and self._cap-before-self._reserve<8:
            return finish('hypothesis','final_reserve_protected')
        if limit<4:return finish('hypothesis','identity_budget')
        self._controller+=4
        if not self._identity(world,token):return finish('refused','foreign_or_stale_session')
        if limit<8:return finish('hypothesis','identity_budget')
        # Reserve final identity check and independent verification resource.
        def available():
            return max(0,min(limit-(self._work()-before)-4,self._cap-self._work()-self._reserve-4))
        try:
            while self._ready is None:
                if self._pending is None:
                    self._pending=next(self._generator)
                n=self._pending
                if type(n) is not int or n<0:raise AssertionError('invalid internal charge')
                if n>available():break
                self._r.engine.charge(n);self._pending=None
                # Resume paid operation until its next charge boundary. A
                # zero-cost item is finite and cannot bypass shape limits.
                try:self._pending=next(self._generator)
                except StopIteration as done:self._ready=done.value;break
        except StopIteration as done:self._ready=done.value
        except _Stop as ex:
            self._terminal=('hypothesis',str(ex));self._closed=True
        except (_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:
            self._terminal=('refused',str(ex));self._closed=True
        if self._terminal:
            self._controller+=4
            return finish(*self._terminal)
        result=None;complete=False;close_after=False;status='hypothesis';reason='paused_before_paid_operation'
        if self._ready is not None:
            reason='ready_for_independent_current_closure'
            if final:
                remaining=min(limit-(self._work()-before)-4,self._cap-self._work()-4,self._budget.max_work_units)
                if remaining>0:
                    v=verify_regular(self._binding,world,self._laws,self._ready,pin=self._pin,query=self._q,
                                     budget=replace(self._budget,max_work_units=remaining),catalog_budget=self._cb)
                    self._verify+=v.work
                    if v.ok:result=self._ready;complete=True;status=result.status;reason=v.reason
                    else:
                        reason=v.reason
                        close_after=v.reason not in ('work_limit','catalog_work_limit')
                else:reason='final_verification_budget'
        self._controller+=4
        if not self._identity(world,token):return finish('refused','stale_session')
        if complete or close_after:self._closed=True
        return finish(status,reason,result,complete)

def issue_right_continuation(binding,world,pin,query,laws,*,token,total_work_units,admission_budget,verification_reserve,
                             budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Pay actual full specialized right-linear grammar admission on same
    immutable owner Map and complete caller law catalog. Explicit admission
    and final reserve; no externally supplied admission/continuation state."""
    if any(type(x) is not int or x<0 for x in (total_work_units,admission_budget,verification_reserve)) or total_work_units>MAX_WORK or verification_reserve>total_work_units or token is None or not isinstance(budget,RecursiveBudget) or not isinstance(catalog_budget,CatalogBudget):
        raise ValueError('explicit bounded admission/total/final reserve')
    controller=0
    def finish(session,status,reason,read=0):
        out=RightContinuationIssue(session,status,reason,read+controller,read,controller,total_work_units)
        assert out.work<=total_work_units
        return out
    if min(admission_budget,total_work_units-verification_reserve)<4:return finish(None,'hypothesis','admission_budget')
    controller=4
    if (type(binding) is not HKBReadBinding or binding.source_sha256!=PINNED_CORE_SHA256 or not _binding_current(binding)
        or type(world) is not binding.map_type or type(pin) is not CatalogPin or not isinstance(query,Query)
        or query.object is not None or type(laws) is not tuple or world.version!=pin.generation or world.scope_versions.get(pin.context,'')!=pin.scope_version):
        return finish(None,'refused','unbound_current_catalog')
    cap=min(admission_budget-controller,total_work_units-verification_reserve-controller,budget.max_work_units)
    r=_ResumableRegular(binding,world,pin,query,laws,replace(budget,max_work_units=max(0,cap)),catalog_budget)
    try:r.preflight()
    except _Stop as ex:return finish(None,'hypothesis',str(ex),r.engine.work)
    except _Ineligible as ex:return finish(None,'ineligible',str(ex),r.engine.work)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return finish(None,'refused',str(ex),r.engine.work)
    # Subsequent driver meters global read+controller+cert reserve, retaining
    # shape limits. No external mutable preflight token.
    rb=replace(budget,max_work_units=min(total_work_units,budget.max_work_units));r.b=rb;r.engine.b=rb
    s=RightRecursiveContinuation(_ISSUER,r,binding,world,pin,query,laws,token,total_work_units,
                                 verification_reserve,controller,budget,catalog_budget)
    return finish(s,'admitted','exact_right_linear_grammar',r.engine.work)
