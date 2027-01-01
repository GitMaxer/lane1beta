"""Detached immutable source ledger for mid-route geometry changes.

Receipt replay checks the Y557 transition contract, not independent
native event provenance. Do not treat this ledger as physical authority.
A new map is allowed only on wholly unobserved positive facets. Never
synthesize previously missing values, reset the clock, or replenish cost.
"""
from dataclasses import dataclass,asdict,replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import start,transition,verify
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,pair,unpair

@dataclass(frozen=True)
class Ledger:
 source_pin:str
 h_sha:str
 start_tick:int
 next_tick:int
 budget:tuple
 spent:tuple
 max_ticks:int
 scale:float
 measured:dict
 seen:dict
 epoch_ids:tuple
 chain:str
 seal:str=""
 physical_authority:bool=False

def _seal(l):
 return digest({k:v for k,v in asdict(l).items() if k!="seal"})

def _factual(q,m):
 if type(q) is not QualifiedPacket:raise ValueError('typed current source required')
 return q.validate(m)

def begin(q,m,tick,budget,scale,max_ticks=64):
 p=_factual(q,m)
 if type(tick) is not int or tick<0 or type(max_ticks) is not int or not 1<=max_ticks<=64 or F(*budget)<=0 or not np.isfinite(scale) or scale<=0:raise ValueError('invalid global scope')
 budget=pair(F(*budget));h=p.h()
 l=Ledger(p.source_pin,p.h_sha,tick,tick+1,budget,(0,1),max_ticks,float(scale),pack(np.zeros_like(h)),pack(np.zeros(h.shape,dtype=bool)),(),digest([p.source_pin,p.h_sha,tick,budget,max_ticks,float(scale)]));return replace(l,seal=_seal(l))

def validate(q,m,l):
 p=_factual(q,m);h=p.h()
 if type(l) is not Ledger or l.seal!=_seal(l) or l.physical_authority is not False or l.source_pin!=p.source_pin or l.h_sha!=p.h_sha or not l.start_tick<l.next_tick<=l.start_tick+l.max_ticks+1 or not 0<=unpair(l.spent)<=unpair(l.budget) or not np.isfinite(l.scale) or l.scale<=0:raise ValueError('stale ledger scope')
 seen=unpack(l.seen);v=unpack(l.measured)
 if seen.dtype!=np.bool_ or v.shape!=h.shape or seen.shape!=h.shape or not np.isfinite(v).all() or np.any(seen & ~(h>0)) or np.any(v[~seen]!=0) or np.any(v[seen]<=0) or np.max(abs(v[seen]-h[seen]),initial=0)>1e-4:raise ValueError('invalid factual ledger')
 positives=h>0
 if np.any(seen.any(axis=1)&np.any(positives & ~seen,axis=1)):raise ValueError('partial facet custody refused')
 return v,seen

def remaining(q,m,l,caps,safe,*,cells=128,active_cap=2):
 v,seen=validate(q,m,l);p=_factual(q,m);h=p.h();pending=(h>0)&~seen
 if not pending.any():return dict(status='complete',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain)
 if l.next_tick>l.start_tick+l.max_ticks or unpair(l.spent)==unpair(l.budget):return dict(status='global_budget_refusal',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain)
 try:g=choose(pending,caps,safe,cells=cells,active_cap=active_cap)
 except ValueError:return dict(status='geometry_refusal',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain)
 if g.lower_ticks>l.start_tick+l.max_ticks-l.next_tick+1:return dict(status='global_time_bound_refusal',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain)
 x=np.zeros((g.zones,g.cells),dtype=h.dtype)
 for i,(z,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)):
  x[z,j:j+4]=np.where(pending[i],h[i],0)
 assert (x>0).sum()==pending.sum()
 return dict(status='mapped_residual',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain,geometry=g,target=pack(x),remaining_budget=pair(unpair(l.budget)-unpair(l.spent)),remaining_ticks=l.start_tick+l.max_ticks-l.next_tick+1)

def _map_target(q,m,l,g):
 r=remaining(q,m,l,g.capacities,g.safe,cells=g.cells,active_cap=g.active_cap)
 if r['status']!='mapped_residual' or r['geometry']!=g:raise ValueError('stale residual geometry')
 return unpack(r['target'])

def append_epoch(q,m,l,g,p,records):
 """Sequential exact transition replay; raw native provenance is external.

 A real attempted tick spends its represented mass even on failed reads.
 Epoch ends at any prefix boundary; refusal or complete is not required.
 """
 v0,s0=validate(q,m,l);v=v0.copy();seen=s0.copy();h=_factual(q,m).h();x=_map_target(q,m,l,g)
 verify(p)
 if p.source_pin!=l.source_pin or p.h_sha!=l.h_sha or p.g_sha!=g.identity or p.zone_sha!=pack(x)['sha'] or p.scale!=l.scale or unpair(p.budget)>unpair(l.budget)-unpair(l.spent) or not records:raise ValueError('wrong residual plan or empty/replayed epoch')
 if len(records)>l.start_tick+l.max_ticks-l.next_tick+1:raise ValueError('global elapsed budget')
 # Every pending positive coordinate exactly once in the epoch plan,
 # including complete original facets. No reused measured coordinate.
 pos_to_facet={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)) for k in range(4)}
 covered=set()
 for z,bs in enumerate(p.batches):
  for b in bs:
   fs={}
   for pos in b.positions:
    i,k=pos_to_facet[z,pos]
    if seen[i,k] or h[i,k]<=0 or (z,pos) in covered:raise ValueError('wrong or duplicate residual coordinate')
    covered.add((z,pos));fs.setdefault(i,set()).add(k)
   if any(ks!=set(np.flatnonzero(h[i]>0)) for i,ks in fs.items()):raise ValueError('split factual facet')
 if covered!=set(zip(*np.nonzero(x>0))):raise ValueError('incomplete epoch target')
 s=start(p,l.next_tick-1);chain=l.chain
 for r in records:
  ns,rr=transition(p,s,r['decision'],r['deliveries'],r['frame'],r['readback'])
  if digest(rr)!=digest(r):raise ValueError('receipt replay mismatch')
  if r['decision']['mode']!='correct':raise ValueError('sham not eligible for factual custody')
  for z,j in enumerate(rr['decision']['batches']):
   if j is None or not rr['qualified'][z]:continue
   b=p.batches[z][j]
   for pos,kb in zip(b.positions,b.branches,strict=True):
    i,k=pos_to_facet[z,pos]
    if seen[i,k]:raise ValueError('factual coordinate reused')
    seen[i,k]=True;v[i,k]=rr['readback'][z][kb]/p.scale
  chain=digest([chain,p.identity,rr['chain'],s.next_tick]);s=ns
 spent=unpair(l.spent)+unpair(s.spent)
 if spent>unpair(l.budget):raise ValueError('global represented dose exhausted')
 out=Ledger(l.source_pin,l.h_sha,l.start_tick,s.next_tick,l.budget,pair(spent),l.max_ticks,l.scale,pack(v),pack(seen),(*l.epoch_ids,digest([p.identity,l.next_tick,l.chain])),chain)
 out=replace(out,seal=_seal(out));validate(q,m,out)
 # Exact original captured values remain immutable across all epochs.
 assert np.array_equal(v[s0],v0[s0]) and _factual(q,m).h_sha==l.h_sha
 return out

def finish(q,m,l):
 v,seen=validate(q,m,l);p=_factual(q,m)
 if not np.array_equal(seen,p.h()>0):raise ValueError('incomplete factual read')
 return dict(status='detached_numeric_only',physical_authority=False,source_pin=l.source_pin,h_sha=l.h_sha,ledger_chain=l.chain,values=v,max_error=float(np.max(abs(v-p.h()))),spent=l.spent,ticks=l.next_tick-l.start_tick-1)

def replay(q,m,tick,budget,scale,epochs,max_ticks=64):
 """Rebuild from original explicit scope and all receipts; never trust a
 caller-resealed serialized ledger. Provenance remains external."""
 l=begin(q,m,tick,budget,scale,max_ticks)
 for g,p,rows in epochs:l=append_epoch(q,m,l,g,p,rows)
 return l
