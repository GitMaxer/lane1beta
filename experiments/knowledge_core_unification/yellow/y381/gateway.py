"""Experimental token-resolved actual archived physical read, no caller key."""
import json
import numpy as np
from ..y276.bank import canonical,digest
from .receipt import unpack
from ..y350.relation import key,centered,PLACES
from ..y371.gateway import FactorComposition
from ..y379.route import StrictRoute

def receipt_pin(row):
    """Digest the complete source-bound archive row, not just self-hashed arrays."""
    return digest(canonical(row))

class Gateway:
    def __init__(self,route,chart,seed):
        if type(route) is not StrictRoute or type(chart) is not FactorComposition or route._memory is not chart._memory or type(seed) is not int:
            raise ValueError('same current route/chart owner')
        self._route=route;self._chart=chart;self._base=chart._base;self._seed=seed
    def _prepare(self,r,*,expected_receipt_pin):
        # The independent archive observer retains this digest before transit.
        # A caller-rehashed basal payload is not itself proof of capture.
        if (type(r) is not dict or set(r)!={'ids','proof','pins','rows','first'} or
                type(expected_receipt_pin) is not str or len(expected_receipt_pin)!=64 or
                any(c not in '0123456789abcdef' for c in expected_receipt_pin)):
            raise ValueError('external physical receipt pin required')
        raw_packet=canonical(r)
        if digest(raw_packet)!=expected_receipt_pin:raise ValueError('physical receipt changed')
        r=json.loads(raw_packet) # no caller aliases after the pin check
        if (type(r['first']) is not int or not 0<=r['first']<8 or
                type(r['ids']) is not list or not 1<=len(r['ids'])<=4096 or
                any(type(i) is not int or not 0<=i<=50256 for i in r['ids'])):
            raise ValueError('typed native token/event index')
        resolved=self._route.route(r['ids'])
        if resolved is None:raise ValueError('named route refused')
        k,p,ps=resolved;s=k[5];ctx=next(c for c,place in PLACES.items() if tuple(k[:3])==place)
        if p!=r['proof'] or canonical(ps)!=canonical(r['pins']):raise ValueError('source/receipt mismatch')
        frames=tuple(r['rows'])
        if not 1<=len(frames)<=8:raise ValueError('bounded archive frame')
        first=None
        for i,z in enumerate(frames):
            if type(z['tick']) is not int or z['tick']<0 or (i and z['tick']!=frames[i-1]['tick']+1):raise ValueError('physical frame clock')
            if z['raw']['dtype']!='<f4' or z['sources']['dtype']!='<i4' or type(z['current_events']) is not int or not 0<=z['current_events']<=128:raise ValueError('typed physical event')
            raw=unpack(z['raw']);src=unpack(z['sources'])
            if raw.shape!=src.shape or raw.shape!=(128,) or not np.isfinite(raw).all() or not np.isin(src,(-2,-1,0,1)).all() or not np.array_equal(src==-1,raw==0) or np.count_nonzero(src>=0)!=z['current_events']:
                raise ValueError('physical source/activity mismatch')
            if first is None and np.any(src>=0):first=i
        if first is None or first!=r['first']:raise ValueError('no exact current physical observation')
        z=frames[first]
        if z['lanes']['basal']['dtype']!='<f4':raise ValueError('typed physical basal')
        basal=unpack(z['lanes']['basal'])
        if basal.shape!=(2,128) or not np.isfinite(basal).all() or np.any(basal<0):raise ValueError('physical basal')
        x=centered(basal,self._seed,'factor',ctx)
        if x is None:raise ValueError('no physical feature')
        physical=digest(canonical([self._base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,x,p,ps,physical
    def read_many(self,rows,*,expected_receipt_pins):
        with self._chart._lock,self._base._lock:
            self._chart._current()
            if self._route._memory is not self._chart._memory:raise ValueError('route and chart epochs differ')
            epoch=self._route._memory.epoch;rroot=self._route._seal;croot=self._chart.root;broot=self._base.root
            rows=tuple(rows);pins=tuple(expected_receipt_pins)
            if not 1<=len(rows)<=65536 or len(pins)!=len(rows):raise ValueError('bounded reads and one external pin per receipt')
            prepared=[self._prepare(r,expected_receipt_pin=p) for r,p in zip(rows,pins,strict=True)];ctxs=tuple(dict.fromkeys(r[1] for r in prepared if r[1]!='A'))
            plan=self._chart.issue_many(ctxs) if ctxs else None;base_plan=plan.base_plan if plan else self._base.issue()
            out=np.empty((len(rows),32));indices=[];req=[]
            for i,(s,ctx,x,p,ps,physical) in enumerate(prepared):
                if ctx=='A':out[i]=self._base.predict(key(s,'A'),x,base_plan)
                else:indices.append(i);req.append((s,ctx,x,p,ps,physical))
            if req:out[indices]=self._chart.predict_many(req,plan)
            if self._route._memory.epoch!=epoch or not self._route._memory.current() or self._route._seal!=rroot or self._chart.root!=croot or self._base.root!=broot:
                raise ValueError('source changed')
            out.flags.writeable=False;return out
