"""Causal online positive-support carrier in original exact trained owner.
No stock lookahead, no added warmup, no operating full physical Receipt.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from pathlib import Path
from contextlib import ExitStack,contextmanager
from functools import wraps
import json
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities,branch_increment
from experiments.knowledge_core_unification.yellow.y483.capture import before
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,audit,compare_strict,check_plan_current,unpack,pack,digest,audit_trailing
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y458.chart import transmit as lexical_transmit
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
POLICY_SHA='67d080c6008da2c4ef14d042542734472b32e85bd5022a663d616eed39b46a7d'
PROMPT='Observe the neutral laboratory reference.'
CONTROLS=('stock_shadow','carrier_lexical','measured','mask_only','neutral','sham')

def get_policy(path):
 raw=Path(path).read_bytes();assert sha256(raw).hexdigest()==POLICY_SHA;d=json.loads(raw)['models']['threshold'];return Policy(**{k:tuple(v) if isinstance(v,list) else v for k,v in d.items()})

def immediate(pre,z):
 """Sealed threshold score uses only pre-tick somatic threshold and safety.
 No invented history; when eight actual frames exist, crosscheck canonical
 adapter. Partial actual history is archived, never padded or used."""
 if type(z) is not int or z not in (0,1):raise ValueError('column')
 chem=np.asarray(pre['chem'],float);assert chem.shape==(2,4) and np.isfinite(chem).all() and (chem>=0).all()
 safe=bool(pre['phase']=='awake' and min(chem[:,0])>=.25 and max(chem[:,1].max(),chem[:,3].max())<=.75)
 raw=pre['pyr_raw'][z];vs=unpack(raw['v_s']);refr=unpack(raw['refr']);assert vs.shape==refr.shape and vs.size==128
 eligible=refr<=0;assert abs(float(eligible.mean())-pre['phys'][z]['refr_eligible'])<=1e-12
 thr=float(vs[eligible].max()) if eligible.any() else float(vs.min()-50.)
 out=dict(threshold=thr,safe=safe)
 if len(pre['history'])==8:
  b=pre_features(pre,z);assert b['threshold']==thr and b['safe']==safe
 return out

def query(core):return core._prepare_language_query(PROMPT,core.compute_stimulus_vec64(core.encode_text(PROMPT)),fast=False,hippocampal_learning_override=False)

@dataclass(frozen=True)
class OnlineSupportObservation:
 status:str;reason:str;source_pin:str;field_sha:str;generation:str;plan_sha:str;native_sha:str;observed:int;assigned:int;declared_structural_zeros:int;zero_mask_sha:str;max_error:float|None;values:bytes|None

def serialize(r):
 d=asdict(r);d['values']=None if r.values is None else r.values.hex();return d

def issue(q,m,codecs,trees,plan,policy,run):
 """Independently replay pre decision, exact delivery and actual readback.
 Structural zeros are explicitly source-declared, never physically claimed."""
 if type(q) is not QualifiedPacket:raise ValueError('current packet required')
 p=q.validate(m);check_plan_current(plan,p.h().reshape(2,128),p.source_pin,[c.map_sha for c in codecs],policy)
 for c,t in zip(codecs,trees,strict=True):c.verify(t)
 hist=[]
 for row in run['records']:
  if row['pre']['history']!=hist[-8:]:raise ValueError('noncausal or invented event history')
  r=row['receipt'];tick=r['frame']['tick'];assert tuple(row['pre']['clock'])==(tick-1,tick-1) and row['pre']['slot']==(tick-run['start'][0]-1)%8;hist.append(opportunities([r['frame']])[0,:,0].tolist())
  for z,br in enumerate(row['branch_rows']):
   d=r['deliveries'][z]
   if br is None:
    if d is not None:raise ValueError('missing actual branch receipt')
    continue
   if tuple(br['tick'])!=(r['frame']['tick'],r['frame']['tick']) or not np.array_equal(unpack(br['raw_input']),unpack(d['base'])):raise ValueError('actual native branch input or clock mismatch')
   if np.any(unpack(d['realized'])>0):
    try:v=branch_increment(trees[z],br)[list(codecs[z].actual_branches)]
    except ValueError:
     if r['readback'][z] is not None:raise
    else:
     if not np.array_equal(v,np.asarray(r['readback'][z])):raise ValueError('actual branch inverse mismatch')
 replay=audit(plan,policy,run['start'][0],run['mode'],run['records'],pre_adapter=immediate,adjust=allocate);tail=audit_trailing(replay,run['tail']);assert replay['chain']==run['chain'] and tail['physical_ticks']==run['physical_ticks'] and run['physical_ticks']<=64
 v=np.zeros((2,128),float);seen=np.zeros((2,128),bool);h=p.h().reshape(2,128);positive=h>0;n=int(positive.sum())
 if run['mode']!='stock_shadow':
  for row in run['records']:
   r=row['receipt']
   for z,b in enumerate(r['decision']['batches']):
    if b is None or not r['qualified'][z]:continue
    ba=plan.batches[z][b];observed=np.asarray(r['readback'][z])
    for i,j in zip(ba.positions,ba.branches,strict=True):
     if seen[z,i] or not positive[z,i]:raise ValueError('invalid physical support')
     v[z,i]=observed[j]/plan.scale;seen[z,i]=True
 er=float(np.max(abs(v-h)));ok=run['mode']!='stock_shadow' and replay['status']=='support_complete' and np.array_equal(seen,positive) and er<=1e-4
 return OnlineSupportObservation('qualified_online_support' if ok else 'refused','complete_current_positive_support' if ok else ('shadow_no_delivery' if run['mode']=='stock_shadow' else 'incomplete_or_mismatched_positive_support'),p.source_pin,p.h_sha,q.generation,plan.identity,digest([run['chain'],run['tail'],run['start'],run['final_clocks']]),int(seen.sum()),n,256-n,sha256((~positive).tobytes()).hexdigest(),er,v.astype('<f8').tobytes() if ok else None)

def continuous(bridge,pole,receipt,plan,chart,lex,m,q,reference,*,control):
 if type(receipt) is not OnlineSupportObservation or type(bridge) is not Bridge or control not in ('measured','mask_only','neutral'):raise ValueError('explicit qualified online support receipt required')
 bridge.verify(chart,lex,m);pin=PacketPin.capture(q,m);p=q.validate(m);h=p.h().ravel();mask=h>0;n=int(mask.sum())
 if receipt.status!='qualified_online_support' or receipt.values is None or (receipt.source_pin,receipt.field_sha,receipt.generation,receipt.plan_sha)!=(p.source_pin,p.h_sha,q.generation,plan.identity) or receipt.observed!=n or receipt.assigned!=n or receipt.declared_structural_zeros!=256-n or receipt.zero_mask_sha!=sha256((~mask.reshape(2,128)).tobytes()).hexdigest():raise ValueError('current support proof incomplete')
 v=np.frombuffer(receipt.values,'<f8');er=float(np.max(abs(v-h)));assert v.shape==(256,)
 if not np.isfinite(v).all() or not np.all(v[~mask]==0) or er>1e-4 or abs(er-receipt.max_error)>1e-12:raise ValueError('actual field inverse integrity')
 F,P,Q=bridge.matrices();r=v if control=='measured' else mask.astype(float);coef=P@r;d=Q@coef if control!='neutral' else Q@np.ones(len(bridge.names));norm=float(np.linalg.norm(d));ctx,_,delta=bridge.context(pole,reference)
 if norm<=1e-8:raise ValueError('degenerate chart direction')
 y=torch.from_numpy((np.sqrt(.5)*ctx+np.sqrt(.5)*d/norm).copy()).to(pole);pin.verify(q,m)
 return y,dict(control=control,status='online_support_assisted',physically_observed=n,declared_structural_zeros=256-n,field_error=er,native_sha=receipt.native_sha,plan_sha=plan.identity,coefficient=coef.tolist(),context_delta=delta)

def collect(core,q,m,codecs,policy,plan,mode):
 trees=[c.dendrite for c in core.moe_cortex.columns];wt=learned(core);start=clocks(core);hist=[];state=begin(plan,start[0]);records=[];tail=[];decision=None;deliveries={};raw_rows={};slot=0;actual=0;tick=core.life.tick;result=dict(mode=mode,start=start,status='running',records=records,tail=tail)
 before_h=q.validate(m).payload;check_plan_current(plan,q.packet.h().reshape(2,128),q.packet.source_pin,[c.map_sha for c in codecs],policy)
 def hook(*a,**kw):
  nonlocal state,decision,deliveries,raw_rows,slot,actual
  x=a[1] if len(a)>1 else kw['x'];st=clocks(core);assert st[0]==st[1] and st[0]==start[0]+actual;pre=None;deliveries={};raw_rows={};decision=None
  if state.status=='running':
   pre=before(core,x,hist[-8:],0,slot);decision=propose(plan,state,policy,[immediate(pre,z) for z in range(2)],tick=st[0]+1,mode=mode)
  o=tick(*a,**kw);end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];actual+=1;hist.append(opportunities(ff)[0,:,0].tolist());slot+=1
  if decision is not None:
   readback=[]
   for z in range(2):
    row=raw_rows.get(z);c=codecs[z]
    if row is not None and np.any(unpack(deliveries[z]['realized'])>0):
     try:raw=branch_increment(trees[z],row);readback.append(raw[list(c.actual_branches)].tolist())
     except ValueError as ex:row['readback_refusal']=str(ex);readback.append(None)
    else:readback.append(None)
   state,rec=transition(plan,state,decision,[deliveries.get(z) for z in range(2)],ff[0],readback);records.append(dict(pre=pre,receipt=rec,branch_rows=[raw_rows.get(z) for z in range(2)]))
  else:tail.append(dict(frame=ff[0],deliveries=[deliveries.get(z) for z in range(2)]))
  decision=None;return o
 try:
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',hook))
   for z,tr in enumerate(trees):
    orig=tr.step;c=codecs[z]
    def dstep(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):
     if decision is None:
      x=a[0] if a else kw['x_in'];xx=x.detach().cpu().contiguous().numpy();deliveries[_z]=deliver(pack(np.zeros(_c.width,dtype='f4')),xx);return _orig(*a,**kw)
     if _z in deliveries:raise RuntimeError('duplicate current branch call')
     _c.verify(_t);q.validate(m);x=a[0] if a else kw['x_in'];xx=x.detach().cpu().contiguous().numpy();r=deliver(decision['targets'][_z],xx,adjust=allocate);u=x.new_tensor(unpack(r['configured'])).reshape(x.shape);y=x+u;assert torch.equal(y-x,u);row=dict(raw_input=packed(x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core));o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));row['branch_v']=packed(_t.branch_v);deliveries[_z]=r;raw_rows[_z]=row;return o
    st.enter_context(scoped(tr,'step',dstep))
   for _ in range(8):
    slot=0;query(core);assert slot==8
    if state.status!='running':break
  assert state.status!='running' and actual<=64 and actual==len(records)+len(tail) and len(tail)<=7 and q.validate(m).payload==before_h and learned(core)==wt
  result.update(status=state.status,physical_ticks=actual,route_ticks=state.index,tail_ticks=len(tail),spent=state.spent,cursor=state.cursor,chain=state.chain,final_clocks=clocks(core),carrier_end_sha=state_hash(core),carrier_rng=rng_pin())
  receipt=issue(q,m,codecs,trees,plan,policy,result)
  result['field']=serialize(receipt)
  return result,receipt
 except BaseException:raise

@contextmanager
def enter(core,q,m,codecs,policy,plan,bridge,chart,lex,mode,original_reference,logs,transport,matched_reference=None):
 C=type(core);generate=C.pure_neural_generate_response;poles=C.compute_clause_attractor_poles
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  physical='stock_shadow' if mode=='stock_shadow' else ('sham' if mode=='sham' else 'correct')
  run,rec=collect(core,q,m,codecs,policy,plan,physical);logs.append(run)
  @wraps(poles)
  def pw(self,prompt,*args,**kwargs):
   p=poles(self,prompt,*args,**kwargs)
   if self is not core:return p
   if len(p)!=1:transport.append(dict(status='refused_multipole'));return p
   stock=p[0];y=stock;meta=None;reason=None
   if mode in ('stock_shadow','carrier_lexical'):y,meta=lexical_transmit(core,lex,chart,m,prompt,stock)
   elif mode in ('measured','mask_only','neutral') and rec.status=='qualified_online_support' and matched_reference is not None:
    try:y,meta=continuous(bridge,stock,rec,plan,chart,lex,m,q,matched_reference,control=mode)
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='same_support_sham_no_factual_transport'
   else:reason='incomplete_current_online_support_or_unmatched_reference'
   transport.append(dict(mode=mode,stock_pole=packed(stock),actual_pole=packed(y),meta=meta,reason=reason));return [y]
  with scoped(C,'compute_clause_attractor_poles',pw):return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield
