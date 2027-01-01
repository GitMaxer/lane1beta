"""N-zone exact stock carrier contract, detached reference; actual current
native branch/spike/Mesh inverse mandatory, no delegated physical authority.
"""
from dataclasses import dataclass,asdict,replace
from fractions import Fraction as F
import itertools,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y556.map import bind
from experiments.knowledge_core_unification.yellow.y546.facets import pack as whole
from experiments.knowledge_core_unification.yellow.y485.online import Batch,State,pack,unpack,digest,pair,unpair,exact_sum

@dataclass(frozen=True)
class Plan:
 source_pin:str;h_sha:str;g_sha:str;zone_sha:str;map_pins:tuple;electrodes:tuple;gains:tuple;width:tuple;batches:tuple;scale:float;nominal:tuple;budget:tuple;active_cap:int;max_ticks:int;branch_tol:float;identity:str
def pin(x):return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def material(p):return {k:v for k,v in asdict(p).items() if k!='identity'}
def build(q,m,g,trees,*,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5):
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid,SparseCodec
 x=bind(q,m,g);p=q.validate(m);n=g.zones
 if len(trees)!=n or max_ticks!=64 or not math.isfinite(dose) or dose<=0 or not math.isfinite(budget_multiple) or budget_multiple<1 or not 0<branch_tol<=1e-4:raise ValueError('fixed physical scope')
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
 scale=dose/mass;allb=[]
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
 nominal=sum((unpair(b.mass) for bb in allb for b in bb),F(0));data=dict(source_pin=p.source_pin,h_sha=p.h_sha,g_sha=g.identity,zone_sha=pack(x)['sha'],map_pins=tuple(v[5] for v in spec),electrodes=tuple(v[0] for v in spec),gains=tuple(v[1] for v in spec),width=tuple(v[3] for v in spec),batches=tuple(allb),scale=scale,nominal=pair(nominal),budget=pair(nominal*F(float(budget_multiple))),active_cap=g.active_cap,max_ticks=max_ticks,branch_tol=branch_tol)
 plan=Plan(**data,identity="");plan=replace(plan,identity=digest(material(plan)));assert verify(plan);return tuple(cs),plan

def verify(p):
 n=len(p.batches)
 if type(p) is not Plan or n not in (2,3,4) or p.identity!=digest(material(p)) or not all(pin(x) for x in (p.source_pin,p.h_sha,p.g_sha,p.zone_sha)) or type(p.active_cap) is not int or not 1<=p.active_cap<=n or p.max_ticks!=64 or not math.isfinite(p.scale) or p.scale<=0 or not 0<p.branch_tol<=1e-4 or any(len(x)!=n for x in (p.map_pins,p.electrodes,p.gains,p.width)):raise ValueError('current plan contract')
 for z,row in enumerate(p.batches):
  seen=set();e=p.electrodes[z];g=p.gains[z];w=p.width[z]
  if type(w) is not int or not 1<=w<=128 or len(e)!=len(g) or len(set(e))!=len(e) or any(type(i) is not int or not 0<=i<w for i in e) or any(not math.isfinite(v) or v<=1e-6 for v in g):raise ValueError('current physical electrode geometry')
  if row and not pin(p.map_pins[z]):raise ValueError('actual native map')
  for b in row:
   q=unpack(b.correct);sh=unpack(b.sham)
   if q.dtype!=np.float32 or sh.dtype!=np.float32 or q.shape!=(w,) or sh.shape!=q.shape or np.any(q<0) or np.any(sh<0) or len(b.positions)!=len(b.branches) or len(set(b.positions))!=len(b.positions) or len(set(b.branches))!=len(b.branches) or any(type(i) is not int or not 0<=i<128 for i in b.positions) or any(type(j) is not int or not 0<=j<len(e) for j in b.branches) or tuple(e[j] for j in b.branches)!=b.electrodes or seen.intersection(b.positions) or set(np.flatnonzero(q))!=set(b.electrodes) or exact_sum(q)!=exact_sum(sh) or exact_sum(q)!=unpair(b.mass) or exact_sum(q)<=0:raise ValueError('invalid current batch')
   v=np.zeros_like(q);v[list(b.electrodes)]=q[list(b.electrodes)][::-1]
   if not np.array_equal(v,sh) or b.sham_contrast==np.array_equal(q,sh):raise ValueError('current matched sham')
   seen.update(b.positions)
 if sum((unpair(b.mass) for z in p.batches for b in z),F(0))!=unpair(p.nominal) or unpair(p.budget)<unpair(p.nominal):raise ValueError('invalid exact budget')
 return True

def verify_current(q,m,g,trees,codecs,p,**kwargs):
 expected,plan=build(q,m,g,trees,**kwargs)
 if tuple(codecs)!=expected or p!=plan:raise ValueError('stale or forged current source/geometry/afferenct plan')
 return True

def check_state(p,s):
 if type(s) is not State or s.status!='running' or type(s.index) is not int or not 0<=s.index<p.max_ticks or type(s.next_tick) is not int or s.next_tick<1 or len(s.cursor)!=len(p.batches) or any(type(c) is not int or not 0<=c<=len(b) for c,b in zip(s.cursor,p.batches)) or not 0<=unpair(s.spent)<=unpair(p.budget) or not pin(s.chain):raise ValueError('current route state')
def start(p,t):
 verify(p);assert type(t) is int and t>=0
 return State(0,t+1,(0,)*len(p.batches),(0,1),'running',digest([p.identity,t]))
def pending(p,s):
 check_state(p,s)
 remain=unpair(p.budget)-unpair(s.spent)
 need=sum((unpair(b.mass) for z,j in enumerate(s.cursor) for b in p.batches[z][j:]),F(0))
 return dict(required=pair(need),remaining=pair(remain),terminal=need>remain)
def choices(p,s,safe):
 check_state(p,s)
 if len(safe)!=len(p.batches) or not all(type(x) is bool for x in safe):raise ValueError('valid current safe-zone mask')
 eligible=[z for z in range(len(safe)) if safe[z] and s.cursor[z]<len(p.batches[z])]
 out=[]
 for k in range(1,min(p.active_cap,len(eligible))+1):
  for ss in itertools.combinations(eligible,k):
   mass=sum((unpair(p.batches[z][s.cursor[z]].mass) for z in ss),F(0))
   if unpair(s.spent)+mass<=unpair(p.budget):out.append(dict(subset=ss,mass=pair(mass)))
 return out
def propose(p,s,safe,ss,mode='correct'):
 verify(p);check_state(p,s)
 if mode not in ('correct','sham') or len(safe)!=len(p.batches) or not all(type(x) is bool for x in safe):raise ValueError('current physical mode/safety')
 ss=tuple(ss)
 if ss and ss not in [x['subset'] for x in choices(p,s,safe)]:raise ValueError('inadmissible current subset')
 idx=tuple(s.cursor[z] if z in ss else None for z in range(len(p.batches)))
 targets=tuple((p.batches[z][j].correct if mode=='correct' else p.batches[z][j].sham) if j is not None else pack(np.zeros(p.width[z],dtype='f4')) for z,j in enumerate(idx))
 d=dict(plan=p.identity,prior_chain=s.chain,index=s.index,tick=s.next_tick,mode=mode,safe=safe,subset=ss,batches=idx,targets=targets);return dict(d,sha=digest(d))
def events(frame,tick,n,cap):
 if frame['tick']!=tick or len(set(frame['active']))!=len(frame['active']) or not 1<=len(frame['active'])<=cap or any(type(z) is not int or not 0<=z<n for z in frame['active']):raise ValueError('current native routing frame')
 sp=unpack(frame['spikes']);src=unpack(frame['source'])
 if sp.shape!=(n,1,128) or src.shape!=(1,128) or not np.issubdtype(src.dtype,np.signedinteger) or np.any((src<-2)|(src>=n)) or np.any((sp!=0)&(sp!=1)):raise ValueError('current native frame geometry')
 return tuple(bool(z in frame['active'] and np.any(sp[z]>0) and np.any(src==z)) for z in range(n))

def transition(p,s,d,deliveries,frame,readback):
 n=len(p.batches);assert len(deliveries)==len(readback)==n and digest(propose(p,s,d['safe'],d['subset'],d['mode']))==digest(d)
 ev=events(frame,s.next_tick,n,p.active_cap);cur=list(s.cursor);spent=unpair(s.spent);qual=[];reason=[]
 for z in range(n):
  target=unpack(d['targets'][z]);v=deliveries[z];j=d['batches'][z];ok=False;why='no_batch'
  if v is None:
   assert readback[z] is None
   if j is not None:why='missing_current_dendrite'
   qual.append(False);reason.append(why);continue
  if z not in frame['active']:raise ValueError('native inactive zone delivered branch')
  u=unpack(v['realized']);base=unpack(v['base']).reshape(u.shape);assert np.array_equal((base+u)-base,u) and np.array_equal(u,unpack(v['configured'])) and unpair(v['mass'])==exact_sum(u)
  spent+=exact_sum(u)
  if v['status']=='exact':
   ids=target>0;assert np.array_equal(ids,u>0) and exact_sum(u)==exact_sum(target) and np.all(np.abs(u[ids].view('u4').astype('i8')-target[ids].view('u4').astype('i8'))<=16)
  else:assert v['status'] in ('numeric_refusal','no_target') and not np.any(u)
  if j is not None:
   why='numeric_refusal' if v['status']!='exact' else 'missing_current_event' if not ev[z] else 'missing_branch_readback'
   if v['status']=='exact' and ev[z] and readback[z] is not None:
    a=np.asarray(readback[z],dtype='f8');want=u[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);assert a.shape==want.shape and np.isfinite(a).all()
    ok=bool(np.max(abs(a-want))<=p.branch_tol);why='qualified' if ok else 'branch_readback_mismatch'
   if ok:cur[z]+=1
  else:assert not np.any(u) and readback[z] is None
  qual.append(ok);reason.append(why)
 assert spent<=unpair(p.budget);ix=s.index+1;done=all(c==len(b) for c,b in zip(cur,p.batches));status='support_complete' if done else 'horizon_refusal' if ix==p.max_ticks else 'running'
 rec=dict(decision=d,deliveries=deliveries,frame=frame,readback=readback,events=list(ev),qualified=qual,reason=reason,cursor=cur,spent=list(pair(spent)),status=status)
 chain=digest([s.chain,rec]);return State(ix,s.next_tick+1,tuple(cur),pair(spent),status,chain),dict(rec,chain=chain)

def lazy(specs,callback):
 # Exact optimistic key: any fully qualified action costs its fixed nominal
 # represented branch mass. Stock tonic is always zero in this contract.
 ordered=sorted(specs,key=lambda x:(-len(x['subset']),unpair(x['mass']),tuple(x['subset'])))
 if len({tuple(x['subset']) for x in ordered})!=len(ordered):raise ValueError('duplicate current subset')
 winner=None;best=None;tested=[];skipped=[]
 for x in ordered:
  ss=tuple(x['subset']);lb=(-len(ss),unpair(x['mass']),ss)
  if best is not None and lb>=best:
   skipped.append(dict(subset=ss,lower=[lb[0],pair(lb[1]),ss],reason='dominated_by_actual_qualified_stock'));continue
  r=callback(x)
  if tuple(r['subset'])!=ss or r['status'] not in ('qualified','refused'):raise ValueError('actual current candidate receipt required')
  tested.append(ss)
  if r['status']=='qualified':
   if unpair(r['cost_branch'])!=lb[1]:raise ValueError('qualified exact nominal mass')
   if best is None or lb<best:winner,best=r,lb
 return winner,dict(tested=tested,skipped=skipped)
