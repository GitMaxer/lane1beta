"""Alternate-aware detached custody. Rebuild prefix, never trust caller ledger.
No physical authority. Actual receipts still require independent native audit.
"""
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import Ledger,begin,validate,append_epoch,_seal
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y557.plan import start,transition,verify
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpair,pair


def require(c,m):
    if not c: raise ValueError(m)


def replay_prefix(q,m,tick,budget,scale,epochs,max_ticks=64):
    l=begin(q,m,tick,budget,scale,max_ticks)
    for g,p,rows in epochs:
        l=append_epoch(q,m,l,g,p,rows)
    return l


def replay_residual(q,m,tick,budget,scale,epochs,trees,safe,witness,records,*,max_ticks=64):
    """Trust only explicit initial scope, replayed prefix and recomputed witness.
    Caller independently authenticates all initial physical trees and receipts.
    """
    l=replay_prefix(q,m,tick,budget,scale,epochs,max_ticks)
    v0,s0=validate(q,m,l);h=q.validate(m).h();payload=q.validate(m).payload
    d=detached_plan(q,m,l,trees,safe,witness)
    p=d['plan'];c=witness['result']['selected']
    require(verify(p) and p.source_pin==l.source_pin and p.h_sha==l.h_sha and p.scale==l.scale and unpair(p.budget)==unpair(l.budget)-unpair(l.spent),'wrong alternate residual scope')
    require(0<len(records)<=l.start_tick+l.max_ticks-l.next_tick+1,'global absolute tick budget or empty residual')
    v=v0.copy();seen=s0.copy();pending=(h>0)&~seen
    pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)) for k in range(4)}
    cover=set()
    for z,batches in enumerate(p.batches):
        for b in batches:
            fs={}
            for k in b.positions:
                i,j=pos[z,k];require(pending[i,j] and (i,j) not in cover,'nonpending or duplicate alternate coordinate')
                cover.add((i,j));fs.setdefault(i,set()).add(j)
            require(all(ks==set(np.flatnonzero(pending[i])) for i,ks in fs.items()),'split alternate facet')
    require(cover==set(zip(*np.nonzero(pending))),'incomplete alternate plan')
    s=start(p,l.next_tick-1);chain=l.chain
    for r in records:
        require(r['decision']['mode']=='correct','sham never obtains factual custody')
        ns,rr=transition(p,s,r['decision'],r['deliveries'],r['frame'],r['readback'])
        require(digest(rr)==digest(r),'alternate receipt mismatch')
        for z,j in enumerate(rr['decision']['batches']):
            if j is None or not rr['qualified'][z]:continue
            b=p.batches[z][j]
            for k,kb in zip(b.positions,b.branches,strict=True):
                i,jj=pos[z,k];require(not seen[i,jj],'alternate repeats factual custody')
                seen[i,jj]=True;v[i,jj]=rr['readback'][z][kb]/p.scale
        chain=digest([chain,p.identity,rr['chain'],s.next_tick]);s=ns
    spent=unpair(l.spent)+unpair(s.spent)
    require(spent<=unpair(l.budget),'global represented dose exhausted')
    out=Ledger(l.source_pin,l.h_sha,l.start_tick,s.next_tick,l.budget,pair(spent),l.max_ticks,l.scale,pack(v),pack(seen),(*l.epoch_ids,digest([p.identity,l.next_tick,l.chain])),chain)
    out=replace(out,seal=_seal(out));validate(q,m,out)
    require(np.array_equal(v[s0],v0[s0]) and q.validate(m).payload==payload,'old measured prefix or factual h changed')
    return out
