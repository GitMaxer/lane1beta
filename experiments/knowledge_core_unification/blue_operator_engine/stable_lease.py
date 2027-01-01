"""One-shot admission and cheap repeated numerical reads for a stable plan.

Control plane quotes the worst all-pages workload at query onset. No
per-tick plan enumeration or quote, and no caching the weighted g or
native output. Lease may conservatively refuse a plan that would fit
specific sparse masks. Exact source/owner/model lifecycle via session.
"""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
import math
import numpy as np
from .engine import KnowledgeFrame,Cost
from .query_session import PreparedSession,StaleSession
from .work_budget import WorkBudget,BudgetExceeded

@dataclass(frozen=True)
class LeaseAdmission:
    plan:str
    generation_digest:str
    worst_quotes:MappingProxyType
    eligible:tuple[str,...]
    @property
    def execution_permitted(self):return False

class StableLease:
    def __init__(self,runtime,owner,owner_generation,query,frame,tick,budget,*,
                 context=(),atp=1.,ado=0.,history=0.,scalar_budget=math.inf,
                 explore=False,mode='adaptive',fixed=None,cache_bytes=96,cache_nodes=False,
                 known_consecutive=True,trace=False,full_support=False):
        if not isinstance(frame,KnowledgeFrame)or not isinstance(budget,WorkBudget):raise ValueError('frame and named work cap required')
        if type(explore)!=bool or type(trace)!=bool or type(full_support)!=bool:raise ValueError('explicit probe mode')
        self.runtime=runtime;self.budget=budget;self.explore=explore;self.trace=trace;self.closed=False;self.reads=0;self.work=Cost()
        quotes={};eligible=[]
        prereg=runtime.full_support_quotes(trace) if full_support else None
        for name,model in runtime.models.items():
            gen=model.generation
            if (frame.names,frame.widths)!=(gen.names,gen.widths):raise StaleSession('source signature')
            # All pages is a superset of every positive normalized gate mask.
            g=np.ones(len(gen.pages))/len(gen.pages)
            try:
                if prereg is not None:
                    if name not in prereg:continue
                    q=prereg[name]
                else:q=gen._source.quote(frame,g,trace=trace)
                quotes[name]=q;budget.require(q)
            except BudgetExceeded:continue
            eligible.append(name)
        if not eligible:raise BudgetExceeded('no plan within all-pages cap')
        choice=runtime.selector.choose(frame.h,context=context,atp=atp,ado=ado,history=history,
            budget=scalar_budget,explore=explore,mode=mode,fixed=fixed,allowed_plans=eligible)
        self.choice=choice;self.model=runtime.models[choice.name];self.gen=self.model.generation
        self.admission=LeaseAdmission(choice.name,self.gen.content_digest,MappingProxyType(quotes),choice.eligible)
        try:
            self.session=PreparedSession(self.model,owner,owner_generation,query,frame,tick,
                max_payload_bytes=cache_bytes,cache_nodes=cache_nodes,require_consecutive=known_consecutive)
        except Exception:
            if explore:runtime.selector.abandon(choice)
            self.closed=True;raise
    def read(self,owner,owner_generation,query,frame,g,tick):
        if self.closed:raise StaleSession('closed stable lease')
        try:
            x=self.session.read(owner,owner_generation,query,frame,g,tick,self.gen,trace=self.trace)
            q=self.admission.worst_quotes[self.choice.name]
            if any(getattr(x.costs,k)>getattr(q,k)for k in q.__dataclass_fields__ if k!='cached_steps'):
                raise RuntimeError('observed ledger exceeds stable worst quote')
            self.budget.require(x.costs)
        except Exception:
            self.close();raise
        self.reads+=1;self.work=self.work+x.costs;return x
    def finish(self,*,success=None,realized_cost=None):
        if self.closed:raise StaleSession('closed stable lease')
        if success is not None:
            if not self.explore or self.reads<1:raise ValueError('observed sequence feedback requires executed ticket')
            self.runtime.selector.observe(self.choice,success=success,realized_cost=realized_cost)
            self.choice=None
        self.close()
    def close(self):
        if self.closed:return
        if self.explore and self.choice is not None:
            try:self.runtime.selector.abandon(self.choice)
            except ValueError:pass
        self.session.close();self.closed=True
