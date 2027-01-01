"""Detached prefix certificate for a route-observed event window.
Blind identity first, optional literal-route agreement separately; no host STOP.
"""
from __future__ import annotations
import numpy as np
from ..y399.phase import vector,unit
LANES=('mesh_current','spikes')

def _scored(q,prototypes):
    q=unit(q)
    if q is None:return None,None
    score=[]
    for key,v in prototypes.items():
        p=unit(v)
        if p is None:return None,None
        score.append((float(q@p),key))
    score.sort(reverse=True)
    if len(score)<2 or score[0][0]-score[1][0]<=1e-12:return None,None
    return score[0][1],score[0][0]-score[1][0]

def fit(prototypes):
    """Fixed half minimum fit self-vs-rival cosine margin by absolute prefix."""
    if len(prototypes)<2 or any(len(v)!=8 for v in prototypes.values()):raise ValueError('fit windows')
    plan=[]
    for t in range(8):
        lanes={}
        for lane in LANES:
            p={key:np.stack([vector(z,lane) for z in rows[:t+1]]) for key,rows in prototypes.items()}
            margins=[]
            for k,v in p.items():
                w,margin=_scored(v,p)
                if w!=k:break
                margins.append(margin)
            if len(margins)==len(p):lanes[lane]=(p,.5*min(margins))
        plan.append(lanes)
    return plan

def decide(rows,plan):
    if not 1<=len(rows)<=8 or len(plan)!=8:raise ValueError('bounded observed prefix required')
    last=None;prior=None;history=[]
    for t,z in enumerate(rows):
        # Only a new current event can refresh the certificate; inert ticks
        # cannot accumulate two votes for the same observation.
        if z['current_events']<=0:continue
        winners=[];margins=[]
        for lane in LANES:
            if lane not in plan[t]:break
            p,threshold=plan[t][lane];q=np.stack([vector(x,lane) for x in rows[:t+1]])
            w,m=_scored(q,p)
            if w is None or m<threshold:break
            winners.append(w);margins.append(m)
        candidate=winners[0] if len(winners)==len(LANES) and len(set(winners))==1 else None
        history.append(dict(tick=t+1,winner=candidate,margins=margins))
        if candidate is not None and candidate==last:
            return dict(winner=candidate,tick=t+1,previous_active_tick=prior,history=history)
        last=candidate;prior=t+1
    return dict(winner=None,tick=None,previous_active_tick=None,history=history)
