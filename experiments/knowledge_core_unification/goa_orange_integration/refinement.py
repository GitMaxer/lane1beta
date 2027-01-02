"""Budgeted multi-round GOA C reading, with exact unseen-zone certificate.

The order is entirely the caller's existing authoritative ZAP order. No graph
search or new activation policy; read geometry may be adapted by its caller.
A truncated budget produces an explicitly uncertified candidate, never a
permission to use a result in native selection. No factual assertion.
"""
from dataclasses import dataclass,field
from ..goa_orange_reading.reading import LocalReadingSession,ReadResult

@dataclass(frozen=True)
class Refinement:
    status:str
    result:ReadResult|None
    rounds:int
    visited_zones:tuple[int,...]
    remaining_zones:tuple[int,...]
    execution_permitted:bool=field(default=False,init=False)


def refine(session,code,activation,*,threshold=.2,limit=2,max_zones=None,zone_batch=1,**geometry):
    if type(session) is not LocalReadingSession:raise ValueError('current local reader required')
    if type(limit) is not int or limit<1 or type(zone_batch) is not int or zone_batch<1:
        raise ValueError('bounded top-k and zone batch required')
    if any(k in geometry for k in ('zones','adaptive_order','progressive')):raise ValueError('refinement owns staged reading; activation unchanged')
    zones=tuple(activation.zones)
    cap=len(zones) if max_zones is None else max_zones
    if type(cap) is not int or not 0<=cap<=len(zones):raise ValueError('bounded zone budget required')
    result=None;rounds=0
    if not zones:
        result=session.read(code,activation,threshold=threshold,limit=limit,zones=(),**geometry)
        return Refinement('certified_topk',result,1,(),())
    for cursor in range(0,cap,zone_batch):
        part=session.read(code,activation,threshold=threshold,limit=limit,zones=zones[cursor:min(cap,cursor+zone_batch)],**geometry)
        result=part if result is None else session.merge_zones(result,part)
        rounds+=1
        if result.certified_global_topk:
            return Refinement('certified_topk',result,rounds,result.zones_read,tuple(z for z in zones if z not in result.zones_read))
    visited=() if result is None else result.zones_read
    return Refinement('budget_exhausted',result,rounds,visited,tuple(z for z in zones if z not in visited))


def refine_with_incumbent(session,code,activation,*,threshold=.2,limit=2,max_zones=None,zone_batch=1,**geometry):
    """Opt-in R03 exact carry path, same ZAP order and bounded certificate.

    Historical reset path remains a control. Neither serial method overrides
    the strong full progressive default on uniform activation.
    """
    if type(session) is not LocalReadingSession:raise ValueError('current local reader required')
    if type(limit)is not int or limit<1 or type(zone_batch)is not int or zone_batch<1:raise ValueError('bounded top-k and zone batch required')
    if any(k in geometry for k in ('stages','max_stages','stop_early','zones','progressive','adaptive_order')):raise ValueError('refinement owns staged reading')
    zones=tuple(activation.zones);cap=len(zones)if max_zones is None else max_zones
    if type(cap)is not int or not 0<=cap<=len(zones):raise ValueError('bounded zone budget required')
    if cap==0:return refine(session,code,activation,threshold=threshold,limit=limit,max_zones=0,zone_batch=zone_batch,**geometry)
    stages=tuple(zones[i:min(i+zone_batch,cap)]for i in range(0,cap,zone_batch))
    result=session.read_staged(code,activation,stages=stages,threshold=threshold,limit=limit,stop_early=True,**geometry)
    r=result.receipt
    return Refinement('certified_topk'if r.certified_global_topk else 'budget_exhausted',r,len(result.steps),r.zones_read,tuple(z for z in zones if z not in r.zones_read))
