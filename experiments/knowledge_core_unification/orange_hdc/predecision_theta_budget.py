"""Exact pure prospective native gate budget before existing decision prep."""
from native_flat_scope import require
from theta_budget import capture,step

def plan(clock,prep,cap=32):
    require(type(prep)is tuple and 0<len(prep)<=64 and all(type(x)is bool for x in prep)and type(cap)is int and 0<=cap<=256,'bounded explicit existing prep event schedule')
    root=capture(clock);warm=root
    for n in range(cap+1):
        z=warm;first=None
        for i,event in enumerate(prep):
            z,allowed=step(z,event,True)
            if allowed and first is None:first=i
        if first is not None:
            require(capture(clock)==root,'exact nonmutating pre-decision clock')
            return dict(warmup_events=n,first_prep_event=first)
        warm,_=step(warm,True,True)
    require(capture(clock)==root,'exact nonmutating pre-decision clock')
    return None
