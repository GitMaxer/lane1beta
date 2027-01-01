"""Combine independent ZAP, conservative operator quote and adaptive selection."""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from .engine import KnowledgeFrame,Cost
from .prepared import PreparedResonator,PreparedRead
from .selector import OperatorSelector,LocalOperatorSelector,Choice
from .work_budget import WorkBudget,BudgetExceeded

@dataclass(frozen=True)
class Candidate:
    prepared:PreparedResonator
    gate:np.ndarray
    def __post_init__(self):
        if not isinstance(self.prepared,PreparedResonator):raise ValueError('prepared program required')
        g=np.asarray(self.gate,dtype='<f8')
        if g.ndim!=1 or not np.isfinite(g).all() or np.any(g<0) or not np.isclose(g.sum(),1,atol=1e-12):
            raise ValueError('validated independent gate required')
        object.__setattr__(self,'gate',np.frombuffer(g.tobytes(),dtype='<f8'))

@dataclass(frozen=True)
class BudgetedRead:
    choice:Choice
    resolution:PreparedRead
    quotes:MappingProxyType
    eligible:tuple[str,...]

def route(selector,frame,candidates,budget,*,context=(),atp=1.,ado=0.,history=0.,
          scalar_budget=float('inf'),explore=False,mode='adaptive',fixed=None,trace=True):
    """No answer or outcome is accepted at selection. Only chosen plan executes.

    Cost preflight all candidate programs; that overhead is real (not in
    the selected operator ledger). The caller may later observe actual
    measured feedback using the authentic selector ticket.
    """
    if not isinstance(selector,(OperatorSelector,LocalOperatorSelector)) or not isinstance(frame,KnowledgeFrame) or not isinstance(budget,WorkBudget):
        raise ValueError('typed selector, frame, work budget required')
    c=dict(candidates)
    if set(c)!=set(p.name for p in selector.plans) or any(not isinstance(x,Candidate)for x in c.values()):
        raise ValueError('exact candidate names required')
    quotes={};eligible=[]
    for name in c:
        try:
            q=c[name].prepared.quote(frame,c[name].gate,trace=trace)
            quotes[name]=q
            budget.require(q)
        except BudgetExceeded:continue
        eligible.append(name)
    if not eligible:raise BudgetExceeded('no plan within conservative work budget')
    choice=selector.choose(frame.h,context=context,atp=atp,ado=ado,history=history,
                           budget=scalar_budget,explore=explore,mode=mode,fixed=fixed,
                           allowed_plans=eligible)
    try:
        # Already preflighted same immutable h/g, so avoid duplicate quote.
        p=c[choice.name];z=p.prepared.read(frame,p.gate,trace=trace)
        q=quotes[choice.name]
        if any(getattr(z.costs,k)>getattr(q,k)for k in q.__dataclass_fields__):
            raise RuntimeError('operator ledger exceeded conservative quote')
        budget.require(z.costs)
    except Exception:
        if explore:selector.abandon(choice)
        raise
    return BudgetedRead(choice,z,MappingProxyType(quotes),tuple(eligible))
