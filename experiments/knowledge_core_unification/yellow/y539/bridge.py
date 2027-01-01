"""Independent same-current preview receipts -> native lexical/continuous controls.
Each speech control forks one actually committed current carrier checkpoint;
no claim of independent carrier repetitions. Full native read rolls back."""
from contextlib import contextmanager
from functools import wraps
from dataclasses import asdict
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y464.append_chart import transmit as lexical
from experiments.knowledge_core_unification.yellow.y466.capture import observe,literal_key,key,route
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair,valid
from experiments.knowledge_core_unification.yellow.y485.online import make_plan
from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation,serialize
from experiments.knowledge_core_unification.yellow.y497.typed_bridge import transmit as measured
from experiments.knowledge_core_unification.yellow.y511.physical import swapped_control
from .preview import trial,CarrierPolicy,compare
from .audit import audit_arm
MODES=('always_stock','preview_stock','preview_active','preview_reverse')
SPEECH=('carrier_lexical','measured','mask_only','amplitude_swap','neutral')

def receipt(q,m,bp,a):
 p=q.validate(m);h=p.h().reshape(2,128);pos=h>0;n=int(pos.sum());v=a['values'];ok=a['field']
 return OnlineSupportObservation('qualified_online_support' if ok else 'refused','independent_same_current_preview_audit',p.source_pin,p.h_sha,q.generation,bp.identity,a['native_sha'],a['observed'],n,256-n,sha256((~pos).tobytes()).hexdigest(),a['field_error'],v.astype('<f8').tobytes() if ok else None)

@contextmanager
def speech_route(core,lex,session,q,bridge,rec,mode,log,reference=None):
 C=type(core);orig=C.compute_clause_attractor_poles;generate=C.pure_neural_generate_response;m=session['memory'];chart=session['chart'];pin=PacketPin.capture(q,m)
 @wraps(orig)
 def pw(self,prompt,*a,**kw):
  p=orig(self,prompt,*a,**kw)
  if self is not core:return p
  if literal_key(core,lex,session,prompt)!=q.address or len(p)!=1:raise ValueError('current exact typed source/pole')
  stock=p[0];x=stock.detach().cpu().numpy();y=x;meta=None
  if mode=='carrier_lexical':y,meta=lexical(chart,core,lex,m,prompt,q.address,x)
  elif mode=='amplitude_swap':y,meta=swapped_control(bridge,chart,core,lex,m,q,pin,rec,x,reference)
  elif mode in ('measured','mask_only','neutral'):y,meta=measured(bridge,chart,core,lex,m,q,pin,rec,x,reference,control=mode)
  elif mode!='sham':raise ValueError('known control')
  out=torch.from_numpy(y.copy()).to(stock);log.append(dict(mode=mode,stock_pole=packed(stock),actual_pole=packed(out),meta=meta));return [out]
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:kw=dict(kw,query_preparation_mode='native')
  return generate(self,*a,**kw)
 with scoped(C,'compute_clause_attractor_poles',pw),scoped(C,'pure_neural_generate_response',gw):yield

def native_panel(core,lex,session,q,bridge,rec,cases,fit,sham=False):
 baseline=state_hash(core);rp=rng_pin();t=clocks(core);rows=[]
 for c in cases:
  ref=None;row=dict(case=c,arms={});rows.append(row)
  for mode in ('sham',) if sham else SPEECH:
   lg=[]
   with speech_route(core,lex,session,q,bridge,rec,mode,lg,ref):r=observe(core,[c],fit)
   assert state_hash(core)==baseline and rng_pin()==rp and clocks(core)==t and len(lg)==1
   if mode=='carrier_lexical':ref=np.frombuffer(bytes.fromhex(lg[0]['stock_pole']['data']),dtype=lg[0]['stock_pole']['dtype']).copy().reshape(lg[0]['stock_pole']['shape'])
   row['arms'][mode]=dict(read=r,route=lg[0]);print(c['id'],mode,r['report']['rows'][0]['observed_output'],r['report']['completed_correct'],flush=True)
 return dict(carrier_state=baseline,carrier_rng=rp,carrier_clock=t,rows=rows)

def carrier_study(core,lex,session,bridge,fits,held,result,save,seed):
 m=session['memory'];p=CarrierPolicy();pin=state_hash(core);rp=rng_pin();t=clocks(core);wt=learned(core);trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
 result['positive_native_branches']=[list(valid(x)) for x in trees];result['physical_attempts']=[];result['D_clock']=t;result['D_rest_sha']=pin;result['D_rng_sha']=rp;result['frozen_weight_sha']=wt;result['original_fit']=[]
 try:cs=pair(trees,pos)
 except ValueError as ex:result['physical_refused']=str(ex);return False
 tt=[dict(w_syn=packed(x.w_syn),mask=packed(x.mask),cascade=packed(x.w_branch_cascade),d=x.d,k=x.k,enable_deep_7level=bool(x.enable_deep_7level),tree_sha=c.tree_sha) for x,c in zip(trees,cs)]
 result['codecs']=[asdict(c) for c in cs];result['trees']=tt
 for f in fits:
  lg=[]
  with route(core,lex,session,lg):read=observe(core,[f],True)
  result['original_fit'].append(dict(case=f,read=read,route=lg));assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t
 result['carrier_policy']=p.identity;save();plans={};chosen={};selected={}
 def run_one(q,bp,mode,callback=None):
  count={'preview':0,'committed':0}
  def cb(r):
   au=audit_arm(r,q,m,cs,tt,bp,innerwt,innerpin,innert);rec=receipt(q,m,bp,au);r['audit']={k:v for k,v in au.items() if k!='values'};r['typed_receipt']=serialize(rec)
   if callback is not None:callback(r,rec)
  with core.evaluation_context():
   innerpin=state_hash(core);innerwt=learned(core);innert=clocks(core)
   r=trial(core,q,m,cs,p,bp,mode,[],count,lambda *a:None,after_carrier=cb)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t and learned(core)==wt and count['preview']==r['preview_ticks'] and count['committed']==r['physical_ticks']
  return r
 for s in result['sources']:
  src=s['id'];q=QualifiedPacket.issue(m,key(src));packet=q.validate(m);bp=make_plan(packet.h().reshape(2,128),cs,packet_pin=packet.source_pin,policy_pin=p.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);plans[src]=(q,bp);a=dict(source=src,source_pin=packet.source_pin,field_sha=packet.h_sha,plan=asdict(bp),arms={});result['physical_attempts'].append(a)
  fc=[x for x in fits if x['source']==src]
  for mode in MODES:
   def callback(r,rec):
    if mode in ('preview_stock','preview_active') and src not in chosen and rec.status=='qualified_online_support':
     chosen[src]=mode;a['selected']=mode;selected[src]=r['audit']['native_sha'];a['fit_panel']=native_panel(core,lex,session,q,bridge,rec,fc,True)
    if mode=='preview_reverse':a['sham_fit_panel']=native_panel(core,lex,session,q,bridge,rec,fc,True,sham=True)
   r=run_one(q,bp,mode,callback);a['arms'][mode]=r;save();print(seed,src,mode,r['status'],r['field']['status'],r['physical_ticks'],r['preview_ticks'],flush=True)
  a['strict_reverse']=compare(a['arms']['preview_active'],a['arms']['preview_reverse']);save()
 eligible=len(chosen)==len(result['sources']) and all(v['read']['report']['completed_correct']==1 for v in result['original_fit']) and all(row['arms'][mode]['read']['report']['completed_correct']==1 for a in result['physical_attempts'] for row in a['fit_panel']['rows'] for mode in ('carrier_lexical','measured'))
 result['fit_gate']=eligible;result['held_attempts']=[];save()
 if not eligible:return False
 # All independent FIT outcomes sealed before held. Repeat actual selected
 # carrier from exact D-rest; require same actual route SHA before reading.
 result['fit_seal']=dict(chosen=chosen,actual_route_shas=selected,no_held_tuning=True);save()
 for a in result['physical_attempts']:
  src=a['source'];q,bp=plans[src];hc=[x for x in held if x['source']==src];h=dict(source=src,original=[]);result['held_attempts'].append(h)
  for c in hc:
   lg=[]
   with route(core,lex,session,lg):r=observe(core,[c],False)
   h['original'].append(dict(case=c,read=r,route=lg));assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t
  def callback(r,rec):
   if rec.status!='qualified_online_support' or r['audit']['native_sha']!=selected[src]:raise ValueError('actual held carrier route mismatch')
   h['panel']=native_panel(core,lex,session,q,bridge,rec,hc,False)
  h['actual_carrier']=run_one(q,bp,chosen[src],callback)
  def sham_cb(r,rec):h['sham_panel']=native_panel(core,lex,session,q,bridge,rec,hc,False,sham=True)
  h['sham_carrier']=run_one(q,bp,'preview_reverse',sham_cb);save()
 return True
