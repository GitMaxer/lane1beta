"""Noninferior whole-facet geometry and explicit grouped native Plan.
Only support and actual positive afferent gains select grouping/width.
No new physical authority: use existing current packet/branch/event guards.
"""
from fractions import Fraction as F
from dataclasses import dataclass,asdict
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y544.geometry import _check
from experiments.knowledge_core_unification.yellow.y546.facets import pack as whole,contiguous,split_count
from experiments.knowledge_core_unification.yellow.y485.online import Batch,Plan,pack,digest,pair,unpair,exact_sum,verify_plan

@dataclass(frozen=True)
class Zone:
 width:int;bins:tuple;bound:F;old_width:int;old_bins:tuple;old_bound:F;old_splits:int;splits:int;reason:str
 def report(self):
  return dict(width=self.width,bins=[list(x) for x in self.bins],bound=pair(self.bound),old_width=self.old_width,old_bins=[list(x) for x in self.old_bins],old_bound=pair(self.old_bound),old_splits=self.old_splits,splits=self.splits,reason=self.reason)

def choose_zone(g,positions,common):
 p=tuple(sorted(positions));base=contiguous(p,[float(x[2]) for x in g[:common]])
 if not p:return Zone(common,(),F(0),common,(),F(0),0,0,'empty_support')
 opts=[]
 for k in range(3,len(g)+1):
  try:r=whole(p,[float(x[2]) for x in g[:k]])
  except ValueError:continue
  if r['count']<=base['count'] and r['bound']<=base['bound']:
   opts.append((r['count'],r['bound'],k,r['bins']))
 if not opts:return Zone(common,base['bins'],base['bound'],common,base['bins'],base['bound'],base['splits'],base['splits'],'whole_facet_noninferiority_refused')
 n,b,k,bins=min(opts)
 if base['splits']==0 and (n,b)==(base['count'],base['bound']):
  return Zone(common,base['bins'],base['bound'],common,base['bins'],base['bound'],0,0,'exact_baseline_no_op')
 return Zone(k,bins,b,common,base['bins'],base['bound'],base['splits'],0,'noninferior_whole_facet')

def select(gains,support):
 g=_check(gains);common=min(map(len,g))
 if len(support)!=2 or not sum(map(len,support)):raise ValueError('two nonempty-total source support zones')
 return tuple(choose_zone(row,pos,common) for row,pos in zip(g,support,strict=True))

def fit_live(trees,positions,h):
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid,SparseCodec
 x=np.asarray(h)
 if x.shape!=(2,128) or not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError('bounded exact positive field')
 support=[tuple(map(int,np.flatnonzero(row>0))) for row in x];z=select([valid(t) for t in trees],support)
 cs=tuple(SparseCodec.fit(t,p,v.width) for t,p,v in zip(trees,positions,z,strict=True))
 return cs,z

def make_grouped(h,codecs,zones,*,packet_pin,policy_pin,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5):
 """Same native Y485 Plan/Batch receipt, exact explicit bins. No caller-picked
 regrouping can claim qualification if it omits/changes source support.
 Recompute selected live geometry before sealing this plan.
 """
 x=np.asarray(h);assert x.shape==(2,128) and x.dtype in (np.float32,np.float64) and np.isfinite(x).all() and np.all((x>=0)&(x<=1))
 def pin(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
 if not (pin(packet_pin) and pin(policy_pin) and len(codecs)==len(zones)==2 and type(max_ticks) is int and max_ticks==64 and math.isfinite(dose) and dose>0 and math.isfinite(budget_multiple) and budget_multiple>=1 and math.isfinite(branch_tol) and branch_tol>0):raise ValueError('fixed source/policy and physical budget')
 specs=[];mass=0.
 for z,(c,ch) in enumerate(zip(codecs,zones,strict=True)):
  if type(ch) is not Zone or c.k!=ch.width:raise ValueError('sealed geometry width')
  e=tuple(c.electrodes);g=tuple(map(float,c.gains));pos=tuple(c.positions);k=c.k;w=c.width
  if not (type(k) is int and type(w) is int and 3<=k<=w<=128 and len(e)==len(g)==k and len(set(e))==k and all(0<=i<w for i in e) and all(math.isfinite(v) and v>1e-6 for v in g) and pin(c.map_sha)):raise ValueError('native positive branch map')
  support=set(np.flatnonzero(x[z]>0).tolist());flat=[i for b in ch.bins for i in b]
  if len(set(pos))!=len(pos) or not set(flat)<=set(pos) or set(flat)!=support or len(flat)!=len(support) or any(not 0<len(b)<=k for b in ch.bins):raise ValueError('explicit grouped support invalid')
  if ch.reason=='noninferior_whole_facet' and split_count(ch.bins)!=0:raise ValueError('whole-facet promise')
  if len(ch.bins)>len(ch.old_bins) or ch.bound>ch.old_bound:raise ValueError('geometry noninferiority')
  bs=tuple(sorted(range(k),key=lambda j:(-g[j],j)));rows=[]
  for pp in ch.bins:
   bb=bs[:len(pp)];mass+=sum(float(x[z,p])/g[b] for p,b in zip(pp,bb));rows.append((pp,bb))
  specs.append((c,e,g,w,tuple(rows)))
 if not mass>0:raise ValueError('empty field')
 scale=float(dose/mass);allb=[]
 for z,(c,e,g,w,rows) in enumerate(specs):
  batches=[]
  for pp,bb in rows:
   raw=np.zeros(w,dtype='f8')
   for p,b in zip(pp,bb):raw[e[b]]=scale*float(x[z,p])/g[b]
   units=np.rint(raw*(2**22)).astype('i8');units[(raw>0)&(units==0)]=1
   if np.max(units,initial=0)>2**24:raise ValueError('dyadic range')
   q=(units.astype('f4')/2**22).astype('f4');assert np.array_equal(q>0,raw>0)
   sh=np.zeros_like(q);assigned=tuple(e[b] for b in bb);sh[list(assigned)]=q[list(assigned)][::-1]
   assert exact_sum(sh)==exact_sum(q) and np.array_equal(sh>0,q>0)
   batches.append(Batch(tuple(pp),bb,assigned,pack(q),pack(sh),pair(exact_sum(q)),not np.array_equal(q,sh)))
  allb.append(tuple(batches))
 nominal=sum((unpair(b.mass) for bb in allb for b in bb),F(0));budget=nominal*F(float(budget_multiple))
 data=dict(packet_pin=packet_pin,field_sha=pack(x)['sha'],map_pins=tuple(c.map_sha for c,*_ in specs),electrodes=tuple(s[1] for s in specs),gains=tuple(s[2] for s in specs),width=tuple(s[3] for s in specs),batches=tuple(allb),scale=scale,nominal=pair(nominal),budget=pair(budget),max_ticks=max_ticks,branch_tol=float(branch_tol),policy_pin=policy_pin)
 p=Plan(**data,identity=digest({k:([list(map(asdict,z)) for z in v] if k=='batches' else v) for k,v in data.items()}))
 assert verify_plan(p);return p

def check_live(trees,positions,h,codecs,zones,plan,*,packet_pin,policy_pin,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5):
 expected_cs,expected_z=fit_live(trees,positions,h)
 if tuple(codecs)!=expected_cs or tuple(zones)!=expected_z:raise ValueError('stale or forged current geometric grouping')
 want=make_grouped(h,expected_cs,expected_z,packet_pin=packet_pin,policy_pin=policy_pin,dose=dose,budget_multiple=budget_multiple,max_ticks=max_ticks,branch_tol=branch_tol)
 if plan!=want:raise ValueError('stale or forged grouped native Plan')
 return True
