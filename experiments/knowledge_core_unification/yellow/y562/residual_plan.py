"""Residual source plan: same factual packet, global scale/budget, actual afferents. Detached only."""
from dataclasses import dataclass,asdict,replace
from fractions import Fraction as F
import itertools,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import _map_target
from experiments.knowledge_core_unification.yellow.y557.plan import Plan,material,verify
from experiments.knowledge_core_unification.yellow.y546.facets import pack as whole
from experiments.knowledge_core_unification.yellow.y485.online import Batch,State,pack,unpack,digest,pair,unpair,exact_sum

def build_residual(q,m,l,g,trees,*,branch_tol=2e-5):
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid,SparseCodec
 x=_map_target(q,m,l,g);p=q.validate(m);n=g.zones;max_ticks=64
 if len(trees)!=n or not 0<branch_tol<=1e-4:raise ValueError('fixed physical scope')
 if tuple(len(valid(t)) for t in trees)!=g.capacities:raise ValueError('stale actual positive branch capacity')
 cs=[];spec=[];mass=0.
 for z,t in enumerate(trees):
  pos=tuple(j+k for i,(owner,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)) if owner==z for k in range(4));support=tuple(map(int,np.flatnonzero(x[z]>0)));K=g.capacities[z]
  if K<3 or not pos:
   if support:raise ValueError('insufficient actual positive afferents')
   cs.append(None);spec.append(((),(),(),int(t.d),(),None));continue
  c=SparseCodec.fit(t,pos,K);cs.append(c);e=tuple(c.electrodes);gains=tuple(c.gains);order=tuple(sorted(range(K),key=lambda j:(-gains[j],j)))
  bins=whole(support,gains)['bins'] if support else ();assert len(bins)==g.demand[z];rows=[]
  for pp in bins:
   bb=order[:len(pp)];mass+=sum(float(x[z,i])/gains[j] for i,j in zip(pp,bb));rows.append((pp,bb))
  spec.append((e,gains,order,c.width,tuple(rows),c.map_sha))
 if mass<=0:raise ValueError('empty field')
 scale=l.scale;allb=[]
 for z,(e,gains,order,w,rows,map_sha) in enumerate(spec):
  batches=[]
  for pp,bb in rows:
   raw=np.zeros(w,dtype='f8')
   for i,j in zip(pp,bb):raw[e[j]]=scale*float(x[z,i])/gains[j]
   u=np.rint(raw*(2**22)).astype('i8');u[(raw>0)&(u==0)]=1
   if np.max(u,initial=0)>2**24:raise ValueError('dyadic range')
   qv=(u.astype('f4')/2**22).astype('f4');assert np.array_equal(qv>0,raw>0)
   sh=np.zeros_like(qv);assigned=tuple(e[j] for j in bb);sh[list(assigned)]=qv[list(assigned)][::-1]
   batches.append(Batch(pp,bb,assigned,pack(qv),pack(sh),pair(exact_sum(qv)),not np.array_equal(qv,sh)))
  allb.append(tuple(batches))
 nominal=sum((unpair(b.mass) for bb in allb for b in bb),F(0));available=unpair(l.budget)-unpair(l.spent)
 if nominal>available:raise ValueError('global remaining physical dose cannot cover residual')
 data=dict(source_pin=p.source_pin,h_sha=p.h_sha,g_sha=g.identity,zone_sha=pack(x)['sha'],map_pins=tuple(v[5] for v in spec),electrodes=tuple(v[0] for v in spec),gains=tuple(v[1] for v in spec),width=tuple(v[3] for v in spec),batches=tuple(allb),scale=scale,nominal=pair(nominal),budget=pair(available),active_cap=g.active_cap,max_ticks=max_ticks,branch_tol=branch_tol)
 plan=Plan(**data,identity="");plan=replace(plan,identity=digest(material(plan)));assert verify(plan);return tuple(cs),plan

def verify_current_residual(q,m,l,g,trees,codecs,p):
 cc,expected=build_residual(q,m,l,g,trees,branch_tol=p.branch_tol)
 if tuple(codecs)!=cc or p!=expected:raise ValueError('stale residual source/geometry/physical plan')
 return True
