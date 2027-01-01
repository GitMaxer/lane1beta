"""Experimental unified numerical operator runtime.

Coordinates immutable h, per-plan prepared banks, independent ZAP g,
hard work admission, delayed plan feedback and generation-bound query cache.
No HKB factual authority, native clock advancement or target IDs. No default
production integration. Caller remains responsible for genuine observed
feedback and owner-generation lifecycle.
"""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
import math
from collections import OrderedDict
import numpy as np
from .engine import KnowledgeFrame,Cost
from .query_session import PreparedModelHandle,PreparedSession,SessionRead,StaleSession
from .selector import OperatorSelector,LocalOperatorSelector,Choice
from .work_budget import WorkBudget,BudgetExceeded
from .budgeted_engine import Candidate

@dataclass(frozen=True)
class OperatorRead:
    query_sha:str
    source_sha:str
    gate_sha:str
    owner_tick:int
    choice:Choice
    resolution:SessionRead
    eligible:tuple[str,...]
    quotes:MappingProxyType
    @property
    def execution_permitted(self):return False

class AdaptiveOperatorRuntime:
    """One explicit in-flight query per selector owner."""
    def __init__(self,models,selector):
        if not isinstance(selector,(OperatorSelector,LocalOperatorSelector)):
            raise ValueError('typed selector required')
        m=dict(models)
        if set(m)!=set(p.name for p in selector.plans) or any(not isinstance(v,PreparedModelHandle)for v in m.values()):
            raise ValueError('one exact generation handle per declared plan')
        self.models=MappingProxyType(m);self.selector=selector;self._active=None;self._full_quotes={}
    def begin(self,owner,owner_generation,query,frame,tick,*,context=(),policy='sequence',
              explore=False,mode='adaptive',fixed=None,cache_bytes=96,cache_nodes=False,
              known_consecutive=True):
        if self._active is not None and not self._active.closed:
            raise RuntimeError('previous query must close before a new owner query')
        q=OperatorQuery(self,owner,owner_generation,query,frame,tick,
                        context,policy,explore,mode,fixed,cache_bytes,cache_nodes,known_consecutive)
        self._active=q;return q
    def full_support_quotes(self,trace=False):
        """One conservative all-page/full-coordinate quote per generation.
        Independent of every source; registration work is explicit.
        """
        gens=tuple(m.generation for m in self.models.values())
        if any(not g.structure_current()for g in gens):raise StaleSession('model structure changed')
        cached=self._full_quotes.get(trace)
        if cached is not None and all(a is b for a,b in zip(cached[0],gens)):return cached[1]
        quotes={}
        for name,model in self.models.items():
            gen=model.generation
            template=KnowledgeFrame(np.ones(64),gen.widths,gen.names)
            gg=np.ones(len(gen.pages))/len(gen.pages)
            try:quotes[name]=gen._source.quote(template,gg,trace=trace)
            except BudgetExceeded:continue
        value=MappingProxyType(quotes);self._full_quotes[trace]=(gens,value)
        return value

    def begin_lease(self,owner,owner_generation,query,frame,tick,budget,**kwargs):
        from .stable_lease import StableLease
        if self._active is not None and not self._active.closed:
            raise RuntimeError('previous query must close before a new owner query')
        lease=StableLease(self,owner,owner_generation,query,frame,tick,budget,**kwargs)
        self._active=lease;return lease


class OperatorQuery:
    def __init__(self,runtime,owner,owner_generation,query,frame,tick,context,policy,explore,mode,fixed,
                 cache_bytes,cache_nodes,known_consecutive):
        if owner is None or owner_generation is None or not isinstance(frame,KnowledgeFrame)or type(tick)!=int or tick<0:
            raise ValueError('exact owner/source/tick required')
        if policy not in ('sequence','volatile')or mode not in ('adaptive','fixed','sham')or type(explore)!=bool:
            raise ValueError('valid policy required')
        if type(cache_bytes)!=int or cache_bytes<0 or type(cache_nodes)!=bool or type(known_consecutive)!=bool:
            raise ValueError('cache policy')
        q=query.encode()if isinstance(query,str)else query
        if not isinstance(q,bytes)or not q or len(q)>65536:raise ValueError('bounded query')
        self.runtime=runtime;self.owner=owner;self.owner_generation=owner_generation;self.query=q
        self.query_sha=sha256(q).hexdigest();self.frame_sha=frame.identity;self.start_tick=tick;self.last_tick=None
        self.context=np.frombuffer(np.ascontiguousarray(context,dtype='<f8').tobytes(),dtype='<f8')
        if self.context.shape!=(runtime.selector.context_dim,)or not np.isfinite(self.context).all():raise ValueError('valid observed context')
        self.policy=policy;self.explore=explore;self.mode=mode;self.fixed=fixed
        self.cache_bytes=cache_bytes;self.cache_nodes=cache_nodes;self.consecutive=known_consecutive
        self.generations={name:m.generation for name,m in runtime.models.items()}
        for name,g in self.generations.items():
            if not g.structure_current()or (g.names,g.widths)!=(frame.names,frame.widths):raise StaleSession('model/source signature')
        self.closed=False;self.current_choice=None;self.session=None;self.pending=None;self.work=Cost();self.reads=0;self._quotes=OrderedDict();self.quote_hits=0
    def _abort(self,reason):
        self.close();raise StaleSession(reason)
    def _pin(self,owner,owner_generation,query,frame,tick):
        if self.closed:raise StaleSession('closed query')
        q=query.encode()if isinstance(query,str)else query
        if owner is not self.owner or owner_generation is not self.owner_generation or q!=self.query or not isinstance(frame,KnowledgeFrame)or frame.identity!=self.frame_sha:
            self._abort('owner/generation/query/source changed')
        if any(self.runtime.models[n].generation is not g or not g.structure_current()for n,g in self.generations.items()):
            self._abort('model generation/structure changed')
        if type(tick)!=int or (self.last_tick is None and tick!=self.start_tick)or (self.last_tick is not None and (tick<=self.last_tick or(self.consecutive and tick!=self.last_tick+1))):
            self._abort('nonmonotone/unknown physical gap')
    def read(self,owner,owner_generation,query,frame,gates,tick,budget,*,atp=1.,ado=0.,history=0.,scalar_budget=math.inf,trace=False):
        self._pin(owner,owner_generation,query,frame,tick)
        if not isinstance(budget,WorkBudget):raise ValueError('explicit work budget required')
        scalar_budget=float(scalar_budget)
        if math.isnan(scalar_budget)or scalar_budget<0:raise ValueError('nonnegative scalar policy budget required')
        if self.policy=='volatile'and self.explore and self.pending is not None:
            raise RuntimeError('observe or abandon previous actual read before next volatile choice')
        if set(gates)!=set(self.runtime.models):raise ValueError('independent gate for each candidate required')
        quotes={};eligible=[];clean={}
        names=(self.current_choice.name,) if self.policy=='sequence' and self.current_choice is not None else tuple(self.runtime.models)
        for name in names:
            h=self.runtime.models[name]
            g=np.asarray(gates[name],dtype='<f8')
            # immutable gating snapshot for preflight and execution
            clean[name]=Candidate(h.generation._source,g).gate
            try:
                # The conservative quote depends only on immutable frame and
                # generation, selected page mask, and trace policy, not g values.
                key=(name,tuple(np.flatnonzero(clean[name])),trace)
                q=self._quotes.pop(key,None)
                if q is None:q=h.generation._source.quote(frame,clean[name],trace=trace)
                else:self.quote_hits+=1
                self._quotes[key]=q
                if len(self._quotes)>32:self._quotes.popitem(last=False)
                quotes[name]=q;budget.require(q)
            except BudgetExceeded:continue
            eligible.append(name)
        if not eligible:
            self.close();raise BudgetExceeded('no plan under explicit work cap')
        if self.policy=='sequence'and self.current_choice is not None:
            choice=self.current_choice
            if choice.name not in eligible or choice.cost>scalar_budget:
                self.close();raise BudgetExceeded('stable plan no longer affordable; query refused')
        else:
            choice=self.runtime.selector.choose(frame.h,context=self.context,atp=atp,ado=ado,history=history,
                budget=scalar_budget,explore=self.explore,mode=self.mode,fixed=self.fixed,allowed_plans=eligible)
            changed=self.current_choice is None or self.current_choice.name!=choice.name
            self.current_choice=choice
            try:
                if changed:
                    if self.session is not None:self.session.close('volatile plan changed')
                    self.session=PreparedSession(self.runtime.models[choice.name],self.owner,self.owner_generation,
                        self.query,frame,tick,max_payload_bytes=self.cache_bytes,cache_nodes=self.cache_nodes,require_consecutive=self.consecutive)
            except Exception:
                if self.explore and self.policy=='volatile':self.runtime.selector.abandon(choice)
                self.close();raise
        if self.session is None:
            self.close();raise RuntimeError('missing selected numerical session')
        try:
            g=clean[choice.name];z=self.session.read(owner,owner_generation,self.query,frame,g,tick,self.generations[choice.name],trace=trace)
            if any(getattr(z.costs,k)>getattr(quotes[choice.name],k)for k in z.costs.__dataclass_fields__):
                # cache hits are a separate trace counter, not work quote.
                if any(getattr(z.costs,k)>getattr(quotes[choice.name],k)for k in z.costs.__dataclass_fields__ if k!='cached_steps'):
                    raise RuntimeError('reported work exceeds conservative bound')
            budget.require(z.costs)
        except Exception:
            if self.explore and self.policy=='volatile':self.runtime.selector.abandon(choice)
            self.close();raise
        actual_eligible=tuple(n for n in eligible if next(p.cost for p in self.runtime.selector.plans if p.name==n)<=scalar_budget)
        record=OperatorRead(self.query_sha,self.frame_sha,sha256(g.tobytes()).hexdigest(),tick,choice,z,actual_eligible,MappingProxyType(quotes))
        self.last_tick=tick;self.work=self.work+z.costs;self.reads+=1
        if self.explore and self.policy=='volatile':self.pending=record
        return record
    def observe_read(self,record,*,success,realized_cost=None):
        if self.closed or not self.explore or self.policy!='volatile' or record is not self.pending:
            raise ValueError('authentic pending volatile read required')
        self.runtime.selector.observe(record.choice,success=success,realized_cost=realized_cost)
        self.pending=None
    def abandon_read(self,record):
        if self.closed or not self.explore or self.policy!='volatile' or record is not self.pending:
            raise ValueError('authentic pending volatile read required')
        self.runtime.selector.abandon(record.choice);self.pending=None
    def finish(self,*,success=None,realized_cost=None):
        if self.closed:raise StaleSession('closed query')
        if self.explore and self.policy=='sequence'and self.current_choice is not None and success is not None:
            if self.reads<1:raise RuntimeError('no observed actual read')
            self.runtime.selector.observe(self.current_choice,success=success,realized_cost=realized_cost)
            self.current_choice=None
        elif success is not None:raise ValueError('sequence feedback only on observed sequence')
        self.close()
    def close(self):
        if self.closed:return
        if self.explore:
            ticket=(self.pending.choice if self.pending is not None else self.current_choice if self.policy=='sequence'else None)
            if ticket is not None:
                try:self.runtime.selector.abandon(ticket)
                except ValueError:pass # stale ticket cannot be fabricated
        self.pending=None
        self._quotes.clear()
        if self.session is not None:self.session.close()
        self.closed=True
