"""Incremental sufficient statistics for Y410's detached temporal latch.
Bounded FP32 archive vectors, FP64 reductions; exact-reference fallback near decisions.
"""
from __future__ import annotations
import numpy as np
from ..y399.phase import vector,unit
from ..y410.latch import LANES,_scored,fit
GUARD=1e-8

class Compiled:
    def __init__(self,prototypes):
        self.plan=fit(prototypes);self.keys=tuple(prototypes);self.samples={};self.norms={}
        for lane in LANES:
            x=np.stack([[vector(z,lane).reshape(-1).astype(float) for z in rows] for rows in prototypes.values()])
            if x.ndim!=3 or x.shape[1]!=8 or x.shape[2]>256 or not np.isfinite(x).all():raise ValueError('bounded fit representation')
            self.samples[lane]=x;self.norms[lane]=np.cumsum(np.sum(x*x,axis=2),axis=1)
    def new(self):return Stream(self)

class Stream:
    def __init__(self,compiled):
        self.c=compiled;self.rows=[];self.query={lane:[] for lane in LANES};self.dots={lane:np.zeros(len(compiled.keys)) for lane in LANES};self.q2={lane:0. for lane in LANES};self.history=[];self.last=None;self.prior=None;self.result=None;self.fallbacks=0;self.decisions=0
    def _score(self,lane,t):
        p,threshold=self.c.plan[t][lane];qnorm=self.q2[lane];pn=self.c.norms[lane][:,t];self.decisions+=1
        def fallback():
            self.fallbacks+=1;return _scored(np.stack(self.query[lane]),p)
        # Bounded physical FP32 receipts (<=2048 terms per complete prefix).
        # Guard intentionally exceeds ordinary FP64 reduction error by orders
        # of magnitude; do not let a near tie or threshold use the fast path.
        if qnorm<=1e-24 or np.any(pn<=1e-24):return fallback()
        scores=self.dots[lane]/np.sqrt(qnorm*pn)
        if not np.isfinite(scores).all():return fallback()
        order=np.argsort(scores);a,b=order[-1],order[-2];margin=float(scores[a]-scores[b])
        if margin<=GUARD or abs(margin-threshold)<=GUARD:return fallback()
        return self.c.keys[a],margin
    def push(self,row):
        if len(self.rows)>=8:raise ValueError('window overflow')
        t=len(self.rows);self.rows.append(row)
        if self.result is not None:return self.result
        for lane in LANES:
            q=vector(row,lane).reshape(-1).astype(float)
            if q.shape!=(self.c.samples[lane].shape[2],) or not np.isfinite(q).all():raise ValueError('bounded held representation')
            self.query[lane].append(q);self.q2[lane]+=float(q@q);self.dots[lane]+=self.c.samples[lane][:,t,:]@q
        if row['current_events']>0:
            winners=[];margins=[]
            for lane in LANES:
                if lane not in self.c.plan[t]:break
                w,m=self._score(lane,t);threshold=self.c.plan[t][lane][1]
                if w is None or m<threshold:break
                winners.append(w);margins.append(m)
            candidate=winners[0] if len(winners)==len(LANES) and len(set(winners))==1 else None
            self.history.append(dict(tick=t+1,winner=candidate,margins=margins))
            if candidate is not None and candidate==self.last:
                self.result=dict(winner=candidate,tick=t+1,previous_active_tick=self.prior,history=self.history.copy());return self.result
            self.last=candidate;self.prior=t+1
        return self.snapshot()
    def snapshot(self):
        return self.result if self.result is not None else dict(winner=None,tick=None,previous_active_tick=None,history=self.history.copy())

def decision_signature(r):return (r['winner'],r['tick'],r['previous_active_tick'],tuple((z['tick'],z['winner']) for z in r['history']))
