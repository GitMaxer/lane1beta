"""Detached causal online schedule/receipt reference. No runtime writes.
Only a before-tick sealed policy may propose slots; actual after-tick event
and observed branch increment are required to advance. No cross-arm inputs.
"""
from dataclasses import dataclass,asdict
from fractions import Fraction as F
from hashlib import sha256
import json,math
import numpy as np


def require(c,reason):
 if not c:raise ValueError(reason)
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pack(a):
 a=np.ascontiguousarray(a);b=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=b.hex(),sha=sha256(b).hexdigest())
def unpack(v):
 b=bytes.fromhex(v['data']);require(sha256(b).hexdigest()==v['sha'],'payload SHA');a=np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']);require(np.isfinite(a).all(),'finite payload');return a
def exact_sum(a):return sum((F(float(v)) for v in np.asarray(a).ravel()),F(0))
def pair(q):return (q.numerator,q.denominator)
def unpair(v):return F(*v)
def _pin(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)

@dataclass(frozen=True)
class Batch:
 positions:tuple; branches:tuple; electrodes:tuple; correct:dict; sham:dict; mass:tuple; sham_contrast:bool
@dataclass(frozen=True)
class Plan:
 packet_pin:str;field_sha:str;map_pins:tuple;electrodes:tuple;gains:tuple;width:tuple;batches:tuple;scale:float;nominal:tuple;budget:tuple;max_ticks:int;branch_tol:float;policy_pin:str;identity:str


def make_plan(fields,codecs,*,packet_pin,policy_pin,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5):
 x=np.asarray(fields);require(x.shape==(2,128) and x.dtype in (np.float32,np.float64) and np.isfinite(x).all() and np.all(x>=0),'exact positive field');require(_pin(packet_pin) and _pin(policy_pin) and len(codecs)==2 and type(max_ticks) is int and max_ticks==64,'fixed owner/packet/policy and horizon');require(math.isfinite(dose) and dose>0 and math.isfinite(budget_multiple) and budget_multiple>=1 and math.isfinite(branch_tol) and branch_tol>0,'predeclared dose/budget/tolerance')
 specs=[];mass=0.
 for z,c in enumerate(codecs):
  e=tuple(c.electrodes);g=tuple(map(float,c.gains));pos=tuple(c.positions);k=c.k;w=c.width;require(type(k) is int and type(w) is int and 2<=k<=w<=128 and len(e)==len(g)==k and len(set(e))==k and all(0<=i<w for i in e) and all(math.isfinite(v) and v>1e-6 for v in g) and _pin(c.map_sha),'native positive branch map');require(len(set(pos))==len(pos) and all(type(p) is int and 0<=p<128 for p in pos),'explicit coordinate support');require(not np.any(x[z,[p for p in range(128) if p not in set(pos)]]),'omitted factual support')
  # Fixed positive coordinates in declared map order, packed into branch
  # batches. Branch order fixed (highest gain then branch ID) before timing.
  bs=tuple(sorted(range(k),key=lambda j:(-g[j],j)));pos=tuple(p for p in pos if x[z,p]>0);rows=[]
  for i in range(0,len(pos),k):
   pp=pos[i:i+k];bb=bs[:len(pp)];mass+=sum(float(x[z,p])/g[b] for p,b in zip(pp,bb));rows.append((pp,bb))
  specs.append((c,e,g,w,tuple(rows)))
 require(mass>0,'no positive factual support');scale=float(dose/mass);allb=[]
 for z,(c,e,g,w,rows) in enumerate(specs):
  batches=[]
  for pp,bb in rows:
   raw=np.zeros(w,dtype='f8')
   for p,b in zip(pp,bb):raw[e[b]]=scale*float(x[z,p])/g[b]
   units=np.rint(raw*(2**22)).astype('i8');units[(raw>0)&(units==0)]=1;require(np.max(units,initial=0)<=2**24,'dyadic range');q=(units.astype('f4')/2**22).astype('f4');require(np.array_equal(q>0,raw>0),'dyadic support');sh=np.zeros_like(q);assigned=tuple(e[b] for b in bb);sh[list(assigned)]=q[list(assigned)][::-1];require(exact_sum(sh)==exact_sum(q) and np.array_equal(sh>0,q>0),'matched sham');batches.append(Batch(pp,bb,assigned,pack(q),pack(sh),pair(exact_sum(q)),not np.array_equal(q,sh)))
  allb.append(tuple(batches))
 nominal=sum((unpair(b.mass) for bb in allb for b in bb),F(0));budget=nominal*F(float(budget_multiple));data=dict(packet_pin=packet_pin,field_sha=pack(x)['sha'],map_pins=tuple(c.map_sha for c,*_ in specs),electrodes=tuple(s[1] for s in specs),gains=tuple(s[2] for s in specs),width=tuple(s[3] for s in specs),batches=tuple(allb),scale=scale,nominal=pair(nominal),budget=pair(budget),max_ticks=max_ticks,branch_tol=float(branch_tol),policy_pin=policy_pin);return Plan(**data,identity=digest({k:([list(map(asdict,z)) for z in v] if k=='batches' else v) for k,v in data.items()}))

@dataclass(frozen=True)
class State:
 index:int;next_tick:int;cursor:tuple;spent:tuple;status:str;chain:str

def verify_plan(plan):
 require(digest({k:v for k,v in asdict(plan).items() if k!='identity'})==plan.identity,'mutated plan receipt')
 for z in range(2):
  seen=set()
  for b in plan.batches[z]:
   q=unpack(b.correct);sh=unpack(b.sham);require(q.shape==sh.shape==(plan.width[z],) and q.dtype==sh.dtype==np.float32 and len(b.positions)==len(b.branches)==len(b.electrodes) and not seen.intersection(b.positions) and tuple(plan.electrodes[z][j] for j in b.branches)==b.electrodes and set(np.flatnonzero(q))==set(b.electrodes) and exact_sum(q)==exact_sum(sh)==unpair(b.mass),'invalid batch witness');expected=np.zeros_like(q);expected[list(b.electrodes)]=q[list(b.electrodes)][::-1];require(np.array_equal(expected,sh) and np.array_equal(q>0,sh>0) and b.sham_contrast==(not np.array_equal(q,sh)),'sham same-support reversal witness');seen.update(b.positions)
 require(sum((unpair(b.mass) for row in plan.batches for b in row),F(0))==unpair(plan.nominal),'nominal mass mismatch')
 return True

def begin(plan,start_tick):
 verify_plan(plan)
 require(type(start_tick) is int and start_tick>=0,'absolute native start tick');return State(0,start_tick+1,(0,0),(0,1),'running',digest([plan.identity,start_tick]))

def check_plan_current(plan,fields,packet_pin,map_pins,policy):
 require(packet_pin==plan.packet_pin and pack(fields)['sha']==plan.field_sha and tuple(map_pins)==plan.map_pins and policy.identity==plan.policy_pin,'stale packet, physical map or sealed policy')


def propose(plan,state,policy,pre_pair,*,tick,mode):
 verify_plan(plan);require(state.status=='running' and state.index<plan.max_ticks and mode in ('correct','sham','stock_shadow') and policy.identity==plan.policy_pin,'invalid online state/mode');require(type(tick) is int and tick==state.next_tick and len(pre_pair)==2,'two current pre-column inputs');pred=[];idx=[];targets=[];contrasts=[];reserved=unpair(state.spent)
 for z in range(2):
  p=policy.predict({'pre':pre_pair[z]});require(type(p['accepted']) is bool,'sealed decision');pred.append(p);j=state.cursor[z];sel=None;reason=p['status'];zero=np.zeros(plan.width[z],dtype='f4')
  if j>=len(plan.batches[z]):reason='zone_complete'
  elif p['accepted']:
   batch=plan.batches[z][j];mass=unpair(batch.mass)
   if mode!='stock_shadow' and reserved+mass>unpair(plan.budget):reason='cumulative_dose_refusal'
   else:sel=j;reserved+=mass if mode!='stock_shadow' else F(0);zero=unpack(batch.correct if mode=='correct' else batch.sham) if mode!='stock_shadow' else zero;reason='proposed'
  idx.append(sel);targets.append(pack(zero));contrasts.append(bool(sel is not None and plan.batches[z][sel].sham_contrast));pred[-1]=dict(p,route_reason=reason)
 data=dict(plan=plan.identity,prior_chain=state.chain,index=state.index,tick=tick,mode=mode,pre_sha=digest(pre_pair),pred=pred,batches=idx,targets=targets,sham_contrast=contrasts);return dict(data,sha=digest(data))


def deliver(target,base,adjust=None,radius=16):
 """Current own-zone base only. Exact per-zone target total or zero refusal.
 No other-arm/current-later-zone information allowed."""
 q=unpack(target);original=np.asarray(base);x=original;require(x.dtype==np.float32 and q.dtype==np.float32 and x.size==q.size and np.isfinite(x).all(),'actual FP32 base');x=x.reshape(q.shape);u=q.copy();status='no_target'
 if np.any(q>0):
  status='exact'
  if not np.array_equal((x+u)-x,u):
   if adjust is None:u=np.zeros_like(q);status='numeric_refusal'
   else:
    u,info=adjust(x,q,radius=radius);u=np.asarray(u,dtype='f4').reshape(q.shape)
    if info.get('status')!='exact':u=np.zeros_like(q);status='numeric_refusal'
  if status=='exact':
   ids=q>0;offset=u[ids].view('u4').astype('i8')-q[ids].view('u4').astype('i8');require(np.array_equal(ids,u>0) and np.all(np.abs(offset)<=radius) and exact_sum(u)==exact_sum(q) and np.array_equal((x+u)-x,u),'represented dose mismatch')
 delta=((x+u)-x).astype('f4');require(np.array_equal(delta,u),'configured/realized mismatch');return dict(status=status,base=pack(original),configured=pack(u),realized=pack(delta),mass=pair(exact_sum(delta)))


def event_pair(frame,tick):
 require(frame['tick']==tick,'current frame tick');sp=unpack(frame['spikes']);src=unpack(frame['source']);require(sp.shape==(2,1,128),'native spike shape');return tuple(bool(z in frame['active'] and np.any(sp[z]>0) and np.any(src==z)) for z in range(2))


def transition(plan,state,decision,deliveries,frame,readback):
 """After actual current tick only. Readback is independently measured
 branch increment, NOT q or an imagined downstream signal."""
 require(len(deliveries)==len(readback)==2 and decision['prior_chain']==state.chain and decision['index']==state.index and decision['tick']==state.next_tick and decision['plan']==plan.identity and digest({k:v for k,v in decision.items() if k!='sha'})==decision['sha'],'decision provenance');events=event_pair(frame,decision['tick']);cur=list(state.cursor);spent=unpair(state.spent);qual=[];reason=[];missing_active=False
 for z in range(2):
  d=deliveries[z]
  if d is None:
   active=decision['batches'][z] is not None;missing_active|=active;qual.append(False);reason.append('missing_active_dendrite' if active else 'missing_inactive_dendrite');continue
  u=unpack(d['configured']);real=unpack(d['realized']);x=unpack(d['base']).reshape(u.shape);q=unpack(decision['targets'][z]);require(np.array_equal((x+u)-x,real) and np.array_equal(real,u) and unpair(d['mass'])==exact_sum(real),'actual realized dose receipt');j=decision['batches'][z];spent+=exact_sum(real);ok=False;why='no_batch'
  if d['status']=='exact':
   ids=q>0;offset=u[ids].view('u4').astype('i8')-q[ids].view('u4').astype('i8');require(np.array_equal(ids,u>0) and np.all(np.abs(offset)<=16) and exact_sum(u)==exact_sum(q),'exact target/support/ULP receipt')
  else:require(d['status'] in ('no_target','numeric_refusal') and not np.any(real),'unexpected dose on refusal')
  if j is not None:
   require(j==cur[z],'out-of-order batch')
   if decision['mode']=='stock_shadow':ok=events[z];why='shadow_event' if ok else 'shadow_missing_event'
   elif d['status']!='exact' or not np.any(real>0):why='numeric_refusal'
   elif not events[z]:why='missing_current_event'
   elif readback[z] is None:why='missing_branch_readback'
   else:
    measured=np.asarray(readback[z],dtype='f8');expected=real[list(plan.electrodes[z])].astype('f8')*np.asarray(plan.gains[z]);require(measured.shape==expected.shape and np.isfinite(measured).all(),'finite physical branch observation');ok=bool(np.max(np.abs(measured-expected))<=plan.branch_tol);why='qualified' if ok else 'branch_readback_mismatch'
   if ok:cur[z]+=1
  else:require(not np.any(real),'unexpected dose without batch')
  qual.append(ok);reason.append(why)
 require(spent<=unpair(plan.budget),'actual cumulative dose bound');idx=state.index+1;done=all(c==len(plan.batches[z]) for z,c in enumerate(cur));status='missing_dendrite_refusal' if missing_active else (('shadow_complete' if decision['mode']=='stock_shadow' else 'support_complete') if done else ('horizon_refusal' if idx==plan.max_ticks else 'running'));receipt=dict(decision=decision,deliveries=deliveries,frame=frame,readback=readback,events=list(events),qualified=qual,reason=reason,cursor=cur,spent=list(pair(spent)),status=status);chain=digest([state.chain,receipt]);return State(idx,state.next_tick+1,tuple(cur),pair(spent),status,chain),dict(receipt,chain=chain)


def audit(plan,policy,start_tick,mode,records,*,pre_adapter=None,adjust=None):
 """Independent deterministic replay. Each record must include actual pre
 state and current frame; no later row enters earlier decision or allocation.
 pre_adapter can be Y483 adapter.pre_features, taking actual before map,z.
 """
 s=begin(plan,start_tick);rows=[]
 for row in records:
  pre=row['pre'];pp=[pre_adapter(pre,z) for z in range(2)] if pre_adapter else pre
  d=propose(plan,s,policy,pp,tick=s.next_tick,mode=mode);require(digest(d)==digest(row['receipt']['decision']),'pre decision replay mismatch')
  deliveries=[None if row['receipt']['deliveries'][z] is None else deliver(d['targets'][z],unpack(row['receipt']['deliveries'][z]['base']),adjust=adjust) for z in range(2)];require(digest(deliveries)==digest(row['receipt']['deliveries']),'current base/dose replay mismatch')
  s,r=transition(plan,s,d,deliveries,row['receipt']['frame'],row['receipt']['readback']);require(digest(r)==digest(row['receipt']),'after-tick receipt replay mismatch');rows.append(r)
 require(s.status!='running','incomplete physical run; not a qualified terminal receipt')
 return dict(status=s.status,route_ticks=s.index,physical_ticks=s.index,next_tick=s.next_tick,spent=s.spent,cursor=s.cursor,chain=s.chain,rows=rows)


def compare_strict(a,b):
 """Post-hoc all-attempt audit only; must not choose/tune future dose/routes.
 Whole adaptive policy comparisons may be valid with divergent schedules,
 but same-slot same-base same-dose controlled claim requires all checks.
 """
 A=a['rows'];B=b['rows'];checks=[];N=max(len(A),len(B))
 for i in range(N):
  if i>=len(A) or i>=len(B):checks.append(dict(tick=i,matched=False,reason='missing_peer_tick'));continue
  x,y=A[i],B[i];d,e=x['decision'],y['decision'];
  if any(v is None for v in x['deliveries']+y['deliveries']):checks.append(dict(tick=d['tick'],matched=False,reason='missing_actual_base'));continue
  base=all(u['base']==v['base'] for u,v in zip(x['deliveries'],y['deliveries']));schedule=d['tick']==e['tick'] and d['batches']==e['batches'];planned=all(exact_sum(unpack(u))==exact_sum(unpack(v)) for u,v in zip(d['targets'],e['targets']));per_zone=all(unpair(u['mass'])==unpair(v['mass']) for u,v in zip(x['deliveries'],y['deliveries']));joint=sum((unpair(u['mass']) for u in x['deliveries']),F(0))==sum((unpair(u['mass']) for u in y['deliveries']),F(0));support=all(np.array_equal(unpack(u['realized'])>0,unpack(v['realized'])>0) for u,v in zip(x['deliveries'],y['deliveries']));contrast=any(d['sham_contrast']) and any(e['sham_contrast']) and any(not np.array_equal(unpack(u['realized']),unpack(v['realized'])) for u,v in zip(x['deliveries'],y['deliveries']));checks.append(dict(tick=d['tick'],contrast=contrast,schedule=schedule,base=base,planned=planned,per_zone=per_zone,joint=joint,support=support,matched=bool(schedule and base and planned and per_zone and joint and support)))
 return dict(strict=bool(N>0 and all(r['matched'] for r in checks)),n=N,matched=sum(r['matched'] for r in checks),mismatch=N-sum(r['matched'] for r in checks),matched_contrasting_ticks=sum(r['matched'] and r.get('contrast',False) for r in checks),matched_no_contrast_ticks=sum(r['matched'] and not r.get('contrast',False) for r in checks),checks=checks,scope='offline all-attempt comparison; not an online allocation')

def audit_trailing(result,trailing):
 """Physical window tails after terminal route status are not route decisions.
 Only real frames, no added sidecar dose, max seven ticks for 8-tick window.
 No lexical-output criterion. Missing native inactive call remains None.
 """
 require(result['status']!='running' and len(trailing)<=7,'trailing window bound')
 tick=result['next_tick']
 for r in trailing:
  event_pair(r['frame'],tick);tick+=1
  require('decision' not in r,'trailing tick cannot carry route decision')
  for d in r['deliveries']:
   if d is None:continue
   x=unpack(d['base']);u=unpack(d['configured']);v=unpack(d['realized']);require(not np.any(u) and not np.any(v) and np.array_equal((x.reshape(u.shape)+u)-x.reshape(u.shape),v) and exact_sum(v)==0,'trailing added dose')
 return dict(route_ticks=result['route_ticks'],trailing_ticks=len(trailing),physical_ticks=result['route_ticks']+len(trailing),status=result['status'],scope='real terminal window tail, no route decisions')
