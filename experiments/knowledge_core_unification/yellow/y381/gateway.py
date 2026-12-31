"""Experimental token-resolved actual archived physical read, no caller key."""
import numpy as np
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y350.relation import key,centered,PLACES
from ..y371.gateway import FactorComposition
from ..y379.route import StrictRoute

class Gateway:
    def __init__(self,route,chart,seed):
        if type(route) is not StrictRoute or type(chart) is not FactorComposition or route._memory is not chart._memory or type(seed) is not int:
            raise ValueError('same current route/chart owner')
        self._route=route;self._chart=chart;self._base=chart._base;self._seed=seed
    def _prepare(self,r):
        resolved=self._route.route(r['ids'])
        if resolved is None:raise ValueError('named route refused')
        k,p,ps=resolved;s=k[5];ctx=next(c for c,place in PLACES.items() if tuple(k[:3])==place)
        if p!=r['proof'] or canonical(ps)!=canonical(r['pins']):raise ValueError('source/receipt mismatch')
        frames=tuple(r['rows'])
        if not 1<=len(frames)<=8:raise ValueError('bounded archive frame')
        first=None
        for i,z in enumerate(frames):
            if type(z['tick']) is not int or (i and z['tick']!=frames[i-1]['tick']+1):raise ValueError('physical frame clock')
            raw=unpack(z['raw']);src=unpack(z['sources'])
            if raw.shape!=src.shape or raw.shape!=(128,) or not np.isfinite(raw).all() or not np.isin(src,(-2,-1,0,1)).all() or not np.array_equal(src==-1,raw==0) or np.count_nonzero(src>=0)!=z['current_events']:
                raise ValueError('physical source/activity mismatch')
            if first is None and np.any(src>=0):first=i
        if first is None or first!=r['first']:raise ValueError('no exact current physical observation')
        z=frames[first];basal=unpack(z['lanes']['basal'])
        if basal.shape!=(2,128) or not np.isfinite(basal).all() or np.any(basal<0):raise ValueError('physical basal')
        x=centered(basal,self._seed,'factor',ctx)
        if x is None:raise ValueError('no physical feature')
        physical=digest(canonical([self._base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,x,p,ps,physical
    def read_many(self,rows):
        with self._chart._lock,self._base._lock:
            self._chart._current()
            if self._route._memory is not self._chart._memory:raise ValueError('route and chart epochs differ')
            epoch=self._route._memory.epoch;rroot=self._route._seal;croot=self._chart.root;broot=self._base.root
            rows=tuple(rows)
            if not 1<=len(rows)<=65536:raise ValueError('bounded reads')
            prepared=[self._prepare(r) for r in rows];ctxs=tuple(dict.fromkeys(r[1] for r in prepared if r[1]!='A'))
            plan=self._chart.issue_many(ctxs) if ctxs else None;base_plan=plan.base_plan if plan else self._base.issue()
            out=np.empty((len(rows),32));indices=[];req=[]
            for i,(s,ctx,x,p,ps,physical) in enumerate(prepared):
                if ctx=='A':out[i]=self._base.predict(key(s,'A'),x,base_plan)
                else:indices.append(i);req.append((s,ctx,x,p,ps,physical))
            if req:out[indices]=self._chart.predict_many(req,plan)
            if self._route._memory.epoch!=epoch or not self._route._memory.current() or self._route._seal!=rroot or self._chart.root!=croot or self._base.root!=broot:
                raise ValueError('source changed')
            out.flags.writeable=False;return out
