"""Bounded exact residual whole-facet geometry + represented Q22 branch-dose
Pareto frontier. Detached, no physical authority, no Y556/Y562 edits.
"""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from dataclasses import asdict,replace
from hashlib import sha256
import math,json
import numpy as np
from experiments.knowledge_core_unification.yellow.y556.map import choose,support_sha
from experiments.knowledge_core_unification.yellow.y546.facets import pack as whole
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack,digest,pair,unpair,exact_sum,Batch
Q=2**22;UNIT_MAX=2**24;MAX_ASSIGNMENTS=200_000;MAX_FACETS=16;DEFAULT_WORK=1_000_000
class SearchLimit(Exception):pass
class Work:
 def __init__(self,cap):
  if type(cap) is not int or cap<1:raise ValueError('positive deterministic work limit')
  self.cap=cap;self.counts=dict(bin_masks=0,local_dp=0,assignments=0,combinations=0)
 def step(self,kind):
  self.counts[kind]+=1
  if sum(self.counts.values())>self.cap:raise SearchLimit('bounded_exact_work_limit')

def require(c,m):
 if not c:raise ValueError(m)

def validate_input(h,seen,gains,safe,scale,budget,ticks,active_cap,cells):
 h=np.asarray(h);seen=np.asarray(seen);n=len(gains)
 require(h.shape==(64,4) and h.dtype in (np.float32,np.float64) and np.isfinite(h).all() and np.all(h>=0) and seen.shape==h.shape and seen.dtype==np.bool_ and not np.any(seen&~(h>0)),'immutable original factual positive support and seen mask')
 pending=(h>0)&~seen;require(not np.any(seen.any(axis=1)&pending.any(axis=1)),'partial original facet custody refused')
 require(n in (2,3,4) and len(safe)==n and all(type(v) is bool for v in safe) and type(cells) is int and cells%4==0 and 4<=cells<=128 and n*cells>=256 and type(active_cap) is int and 1<=active_cap<=n,'bounded actual zone shape')
 gs=tuple(tuple(sorted((float(v) for v in x),reverse=True)) for x in gains)
 require(all(len(x)<=16 and all(math.isfinite(v) and v>1e-6 for v in x) for x in gs),'actual positive native gains')
 require(math.isfinite(scale) and scale>0 and isinstance(budget,F) and budget>=0 and type(ticks) is int and ticks>=0,'immutable global scale/remaining exact budget/time')
 return h,seen,pending,gs

def mapped_slots(active,assign,n,cells):
 # Same source-independent structural zero placement as Y556; positive
 # facet order is canonical, all four coordinates retained together.
 owners=[-1]*64;occ=[0]*n;slots=cells//4
 for i,z in zip(active,assign,strict=True):owners[i]=z;occ[z]+=1
 require(all(v<=slots for v in occ),'bounded whole-facet slots')
 for i in range(64):
  if owners[i]>=0:continue
  options=[z for z in range(n) if occ[z]<slots];require(options,'structural zero slot')
  z=min(options,key=lambda z:(occ[z],z));owners[i]=z;occ[z]+=1
 offsets=[-1]*64;used=[0]*n
 for i,z in enumerate(owners):offsets[i]=4*used[z];used[z]+=1
 require(len(set(zip(owners,offsets)))==64 and all(0<=j<=cells-4 for j in offsets),'exact whole-facet injective mapping')
 return tuple(owners),tuple(offsets)

def represented_units(values,gains,scale):
 """Exactly the existing Y557/Y562 FP64 multiply/divide, np.rint,
 min positive unit and represented FP32 Q22 limit. Cost only."""
 values=tuple(values);gains=tuple(gains);require(0<len(values)<=len(gains),'physical positive bin capacity')
 raw=[]
 for v,g in zip(values,gains,strict=False):
  x=scale*float(v)/float(g)
  if not math.isfinite(x) or x<=0:return None
  raw.append(x)
 u=[]
 for x in raw:
  r=x*Q
  if not math.isfinite(r):return None
  v=int(np.rint(r));v=max(v,1)
  if v>UNIT_MAX:return None
  # Exact represented FP32 dyadic dose, not an ideal unrounded cost.
  q=np.float32(v)/np.float32(Q)
  if F(float(q))*Q!=v:return None
  u.append(v)
 return tuple(u)

def bin_values(h,pending,ids):
 return tuple(float(h[i,j]) for i in ids for j in range(4) if pending[i,j])

def candidate(active,assign,bins,h,pending,gains,scale,active_cap,cells,*,origin):
 n=len(gains);owners,offsets=mapped_slots(active,assign,n,cells);demand=tuple(len(z) for z in bins)
 lower=max(max(demand,default=0),(sum(demand)+active_cap-1)//active_cap)
 load=[0]*n;mass=0;seen=[]
 for z,group in enumerate(bins):
  for ids in group:
   require(tuple(sorted(set(ids)))==ids and ids and all(owners[i]==z for i in ids),'canonical whole facets in actual zone')
   u=represented_units(bin_values(h,pending,ids),gains[z],scale)
   if u is None:return None
   mass+=sum(u);seen.extend(ids);load[z]+=sum(int(pending[i].sum()) for i in ids)
 require(sorted(seen)==list(active) and len(set(seen))==len(active),'all residual whole facets exactly once')
 ratio=max((F(v,len(gains[z])) for z,v in enumerate(load) if v),default=F(0))
 return dict(origin=origin,assignment=list(assign),facet_zone=list(owners),facet_offset=list(offsets),bins=[[list(a) for a in b] for b in bins],demand=list(demand),lower_ticks=lower,total_events=sum(demand),mass_units=mass,load_ratio=list(pair(ratio)))

def baseline_choice(h,pending,gains,safe,scale,active_cap,cells):
 try:g=choose(pending,tuple(map(len,gains)),safe,cells=cells,active_cap=active_cap)
 except ValueError as ex:return None,str(ex)
 active=tuple(map(int,np.flatnonzero(pending.any(axis=1))));assign=tuple(g.facet_zone[i] for i in active);bins=[]
 for z,a in enumerate(gains):
  # Preserve original Y546 support-only exact pattern ordering and offsets.
  pos=tuple(g.facet_offset[i]+j for i in active if g.facet_zone[i]==z for j in range(4) if pending[i,j])
  if not pos:bins.append(());continue
  p=whole(pos,a)['bins'];by={g.facet_offset[i]+j:i for i in active if g.facet_zone[i]==z for j in range(4) if pending[i,j]}
  bins.append(tuple(tuple(sorted({by[v] for v in batch})) for batch in p))
 b=candidate(active,assign,tuple(bins),h,pending,gains,scale,active_cap,cells,origin='Y556_Y546_support_only')
 if b is None:return None,'original represented dyadic range refusal'
 require(b['facet_zone']==list(g.facet_zone) and b['facet_offset']==list(g.facet_offset) and b['demand']==list(g.demand) and b['lower_ticks']==g.lower_ticks and b['total_events']==g.total_events,'original support-only geometry replay')
 b['geometry_sha']=g.identity;b['geometry_optimal']=g.optimal;return b,None

def objective(c):return (c['lower_ticks'],c['total_events'],c['mass_units'])
def preference(c):return (F(*c['load_ratio']),tuple(c['assignment']),tuple(tuple(tuple(x) for x in z) for z in c['bins']))
def key(c):return (*objective(c),preference(c))
def dominates(a,b):
 x=objective(a);y=objective(b);return all(v<=w for v,w in zip(x,y)) and any(v<w for v,w in zip(x,y))

def search(h,seen,gains,safe,scale,budget,ticks,*,active_cap=2,cells=128,work_cap=DEFAULT_WORK):
 h,seen,pending,gs=validate_input(h,seen,gains,safe,scale,budget,ticks,active_cap,cells);hpin=sha256(np.ascontiguousarray(h).tobytes()).hexdigest();sp=tuple(safe)
 n=len(gs);active=tuple(map(int,np.flatnonzero(pending.any(axis=1))));sz=tuple(int(pending[i].sum()) for i in active);slots=cells//4
 baseline,base_reason=baseline_choice(h,pending,gs,sp,scale,active_cap,cells) if active else (None,None)
 avail=budget*Q;available_units=avail.numerator//avail.denominator
 def feasible(c):return c is not None and c['mass_units']<=available_units and c['lower_ticks']<=ticks
 def finish(front,complete,reason,work,states):
  # Original support-only ordering unchanged whenever it already fits.
  selected=baseline if feasible(baseline) else min((c for c in front if feasible(c)),key=key,default=None) if complete else None
  status='complete_no_residual' if not active else 'baseline_feasible' if feasible(baseline) else 'alternate_detached_feasible' if selected is not None else 'proved_no_feasible_geometry' if complete else 'bounded_search_refusal'
  require(sha256(np.ascontiguousarray(h).tobytes()).hexdigest()==hpin,'immutable h bytes')
  data=dict(status=status,physical_authority=False,existing_y562_append_permission=False,scope_limit='detached source-qualified residual geometry/dose feasibility only, no physical event authority',h_bytes_sha=hpin,seen_sha=sha256(np.ascontiguousarray(seen).tobytes()).hexdigest(),pending_support_sha=support_sha(pending),active_facets=list(active),gains=[list(x) for x in gs],safe=list(sp),cells=cells,active_cap=active_cap,scale=float(scale),remaining_budget=list(pair(budget)),remaining_units=available_units,remaining_ticks=ticks,baseline=baseline,baseline_refusal=base_reason if baseline is None else None if feasible(baseline) else 'remaining_dose' if baseline['mass_units']>available_units else 'remaining_time',frontier=front if complete else [],frontier_complete=complete,search_reason=reason,work=work.counts,work_cap=work.cap,assignment_states=states,selected=selected)
  return dict(data,sha=digest(data))
 work=Work(work_cap)
 if not active:return finish([],True,None,work,0)
 sets=[tuple(z for z in range(n) if sp[z] and len(gs[z])>=max(3,s)) for s in sz]
 if any(not opts for opts in sets) or sum(sp[z] and len(gs[z])>=3 for z in range(n))*slots<len(active):
  return finish([],True,'no_safe_whole_facet_capacity',work,0)
 states=math.prod(map(len,sets))
 if len(active)>MAX_FACETS or states>MAX_ASSIGNMENTS:return finish([],False,'bounded_exact_assignment_limit',work,states)
 K=len(active);all_mask=(1<<K)-1
 @lru_cache(None)
 def ids(mask):return tuple(active[j] for j in range(K) if mask>>j&1)
 @lru_cache(None)
 def size(mask):return sum(sz[j] for j in range(K) if mask>>j&1)
 try:
  binscost=[]
  for z,g in enumerate(gs):
   dc={}
   if sp[z] and len(g)>=3:
    for mask in range(1,all_mask+1):
     work.step('bin_masks')
     if size(mask)>len(g):continue
     u=represented_units(bin_values(h,pending,ids(mask)),g,scale)
     if u is not None:dc[mask]=sum(u)
   binscost.append(dc)
  # For fixed zone subset mask and exact bin count, retain the least
  # represented dose partition. Pivot canonicalizes unordered partitions.
  @lru_cache(None)
  def local(z,mask):
   if not mask:return {0:(0,())}
   pivot=mask&-mask;rest=mask^pivot;sub=rest;out={}
   while True:
    work.step('local_dp');b=sub|pivot
    if b in binscost[z]:
     for k,(cost,parts) in local(z,mask^b).items():
      work.step('local_dp');v=(cost+binscost[z][b],(ids(b),)+parts);old=out.get(k+1)
      if old is None or v<old:out[k+1]=v
    if not sub:break
    sub=(sub-1)&rest
   return out
  best={}
  for a in product(*sets):
   work.step('assignments')
   if any(a.count(z)>slots for z in range(n)):continue
   masks=[sum(1<<j for j,v in enumerate(a) if v==z) for z in range(n)]
   opts=[tuple(sorted(local(z,mask).items())) for z,mask in enumerate(masks)]
   if any(not t for t in opts):continue
   for combo in product(*opts):
    work.step('combinations');ks=tuple(k for k,_ in combo);mass=sum(v[0] for _,v in combo);lower=max(max(ks),(sum(ks)+active_cap-1)//active_cap);k=(lower,sum(ks));old=best.get(k)
    if old is not None and mass>old['mass_units']:continue
    load=[sum(sz[j] for j,v in enumerate(a) if v==z) for z in range(n)];ratio=max((F(v,len(gs[z])) for z,v in enumerate(load) if v),default=F(0));parts=tuple(v[1] for _,v in combo); pref=(ratio,a,parts)
    if old is not None and mass==old['mass_units'] and pref>=preference(old):continue
    c=candidate(active,a,parts,h,pending,gs,scale,active_cap,cells,origin='exact_residual_cost_frontier');require(c is not None and c['mass_units']==mass and c['lower_ticks']==lower and c['total_events']==sum(ks),'independent represented partition recomputation');best[k]=c
  allc=list(best.values());front=sorted((c for c in allc if not any(dominates(o,c) for o in allc)),key=key)
  return finish(front,True,None,work,states)
 except SearchLimit as ex:return finish([],False,str(ex),work,states)

def solve_current(q,m,l,trees,safe,*,active_cap=2,cells=128,work_cap=DEFAULT_WORK):
 from experiments.knowledge_core_unification.yellow.y562.epoch import validate
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
 from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
 _,seen=validate(q,m,l);p=q.validate(m);payload=p.payload
 gains=tuple(tuple(v[2] for v in valid(t)) for t in trees)
 r=search(p.h(),seen,gains,safe,l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,active_cap=active_cap,cells=cells,work_cap=work_cap)
 require(q.validate(m).payload==payload,'actual source h bytes unchanged')
 scope=dict(source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain,ledger_seal=l.seal,tree_pins=[BranchCodec.pin(t) for t in trees])
 data=dict(scope=scope,result=r,physical_authority=False,existing_y562_append_permission=False);return dict(data,sha=digest(data))

def detached_plan(q,m,l,trees,safe,witness,*,branch_tol=2e-5):
 """Build structural Y557 plan from verified alternate; current Y562
 append/remap validates Y556 original geometry so do NOT call it for alt.
 """
 from experiments.knowledge_core_unification.yellow.y562.epoch import validate
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import SparseCodec
 from experiments.knowledge_core_unification.yellow.y557.plan import Plan,material,verify
 require(0<branch_tol<=1e-4 and witness['sha']==digest({k:v for k,v in witness.items() if k!='sha'}),'detached alternative witness pin')
 r=witness['result'];expected=solve_current(q,m,l,trees,safe,active_cap=r['active_cap'],cells=r['cells'],work_cap=r['work_cap']);require(digest(expected)==digest(witness),'deterministic alternate witness replay')
 c=r['selected'];require(c is not None and r['status'] in ('baseline_feasible','alternate_detached_feasible'),'no qualified detached residual')
 _,seen=validate(q,m,l);p=q.validate(m);h=p.h();pending=(h>0)&~seen;x=np.zeros((len(trees),r['cells']),dtype=h.dtype)
 for i,(z,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)):x[z,j:j+4]=np.where(pending[i],h[i],0)
 cc=[];batches=[];electrodes=[];gains=[];width=[];pins=[];covered=set()
 for z,t in enumerate(trees):
  pos=tuple(j+k for i,(owner,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)) if owner==z for k in range(4));K=len(r['gains'][z]);bins=c['bins'][z]
  if K<3 or not pos:
   require(not bins,'missing actual positive codec');cc.append(None);electrodes.append(());gains.append(());width.append(int(t.d));pins.append(None);batches.append(());continue
  codec=SparseCodec.fit(t,pos,K);cc.append(codec);e=codec.electrodes;gg=codec.gains;electrodes.append(e);gains.append(gg);width.append(codec.width);pins.append(codec.map_sha);order=tuple(sorted(range(K),key=lambda j:(-gg[j],j)));bb=[]
  for ids0 in bins:
   ids=tuple(ids0);pp=tuple(sorted(c['facet_offset'][i]+j for i in ids for j in range(4) if pending[i,j]));branches=order[:len(pp)];u=represented_units([x[z,i] for i in pp],[gg[j] for j in branches],l.scale);require(u is not None,'represented alternate bin')
   qv=np.zeros(codec.width,dtype='f4');assigned=tuple(e[j] for j in branches);qv[list(assigned)]=np.asarray(u,dtype='f4')/np.float32(Q);sh=np.zeros_like(qv);sh[list(assigned)]=qv[list(assigned)][::-1]
   require(not covered.intersection((z,i) for i in pp),'residual coordinate duplicate');covered.update((z,i) for i in pp);bb.append(Batch(pp,branches,assigned,pack(qv),pack(sh),pair(exact_sum(qv)),not np.array_equal(qv,sh)))
  batches.append(tuple(bb))
 require(covered==set(zip(*np.nonzero(x>0))),'exact complete residual coverage');nom=sum((unpair(b.mass) for zz in batches for b in zz),F(0));require(nom*Q==c['mass_units'] and nom<=unpair(l.budget)-unpair(l.spent),'represented feasible residual exact')
 gsha=c.get('geometry_sha',digest([r['pending_support_sha'],c['facet_zone'],c['facet_offset'],c['bins']]))
 data=dict(source_pin=p.source_pin,h_sha=p.h_sha,g_sha=gsha,zone_sha=pack(x)['sha'],map_pins=tuple(pins),electrodes=tuple(electrodes),gains=tuple(gains),width=tuple(width),batches=tuple(batches),scale=l.scale,nominal=pair(nom),budget=pair(unpair(l.budget)-unpair(l.spent)),active_cap=r['active_cap'],max_ticks=64,branch_tol=float(branch_tol))
 plan=Plan(**data,identity='');plan=replace(plan,identity=digest(material(plan)));require(verify(plan),'structural detached Y557 plan')
 return dict(status='detached_numeric_plan_only',physical_authority=False,existing_y562_append_permission=False,codecs=tuple(cc),plan=plan,target_sha=pack(x)['sha'],source_pin=p.source_pin,h_sha=p.h_sha,witness_sha=witness['sha'])
