"""Independent nominal proposal and actual route-bound structural replay.
No observed-route scope before actual current native shadow.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y590.frontier import search,make_signature,key
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair

def require(c,m):
    if not c:raise ValueError(m)

def proposals(q,m,l,trees,safe):
    _,seen=validate(q,m,l);h=q.validate(m).h();pending=(h>0)&~seen;req=(int(np.flatnonzero(pending.any(1))[0]),);entries=tuple(valid(t) for t in trees);out=[]
    for z in range(4):
        if not safe[z] or len(entries[z])<max(3,int(pending[req[0]].sum())):continue
        cur=tuple(req if i==z else () for i in range(4));sig=make_signature(h,pending,cur,entries,l.scale)
        if sig is None:continue
        r=search(h,seen,entries,safe,(z,),l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,req,sig,explicit=True)
        reg=[x for x in r['region'] if x['current_signature']==sig] if r['complete'] else []
        if not reg or not reg[0]['feasible_frontier']:continue
        best=min(reg[0]['feasible_frontier'],key=key);out.append(dict(zone=z,requested=req,signature=sig,current_mass_units=best['current_mass_units'],full_mass_units=best['mass_units'],lower_ticks=best['forced_lower_ticks'],candidate_sha=best['sha'],search_sha=r['sha'],physical_authority=False))
    return out

def bind_actual(q,m,l,trees,safe,actual_route,owner_sha,root_sha,proposal):
    require(any(digest(a)==digest(proposal) for a in proposals(q,m,l,trees,safe)),'prior exact nominal proposal replay')
    z=proposal['zone'];require(z in actual_route and safe[z] and len(actual_route)==2 and len(set(actual_route))==2,'actual current route coverage required before structural plan')
    _,seen=validate(q,m,l);h=q.validate(m).h();entries=tuple(valid(t) for t in trees);sig=tuple((a,tuple(tuple(v) for v in rows)) for a,rows in proposal['signature']);req=tuple(proposal['requested'])
    r=search(h,seen,entries,safe,actual_route,l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,req,sig,explicit=True)
    require(r['complete'],'actual route complete exact region required')
    matches=[c for x in r['region'] for c in x['feasible_frontier'] if c['sha']==proposal['candidate_sha']];require(len(matches)==1,'identical before-route structural candidate under actual route, no substitution')
    scope=dict(source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,ledger_chain=l.chain,tick=l.next_tick,owner_sha=owner_sha,root_sha=root_sha,tree_pins=[BranchCodec.pin(t) for t in trees])
    w=dict(scope=scope,result=r,prior_proposal_sha=digest(proposal),physical_authority=False,scope_kind='actual_route_validated_prior_nominal_proposal_not_reference_action');w['sha']=digest(w)
    d=_build_verified(q,m,l,trees,w,proposal['candidate_sha']);require(tuple(d['subset'])==(z,) and d['requested']==req and not d['physical_authority'],'actual structural plan exact prior requested facet');return d
