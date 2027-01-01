"""Actual source-owner duration0 and measured8 FIT-only robust margin.
No held outcomes, no synthetic rows, fixed original stock A→B cap."""
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y466.capture import route,observe,key,norm_delta
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y511.physical import codecs_for,anchor,prepare,map_info,enter,serial,JointRefusal,MODES
MARGIN=.02;MAX_ROUNDS=3;HORIZON=8

def qualified_receipt(a):
 rc=a['carrier'][0].get('receipt')
 return rc is not None and rc['status']=='qualified_support_assisted'

def obtain_arm(core,lex,session,q,bridge,trees,codecs,physical,joint,mode,case,fit,ref,pin,rp,t):
 cl=[];tl=[]
 try:
  with enter(core,lex,session,q,bridge,trees,codecs,physical,joint,mode,cl,tl,matched_reference=ref,horizon=HORIZON):rd=observe(core,[case],fit)
 except JointRefusal as ex:
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t
  return dict(mode=mode,status='joint_refused',reason=str(ex),carrier=cl,transport=tl)
 assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t
 return dict(mode=mode,status='complete',read=rd,carrier=cl,transport=tl)

def exact_pair(a,b):
 if a['status']!='complete' or b['status']!='complete' or not qualified_receipt(a) or not qualified_receipt(b):return False
 x,y=a['carrier'][0],b['carrier'][0]
 return bool(x['exact_realized'] and y['exact_realized'] and x['physical_ticks']==y['physical_ticks']==HORIZON and x['receipt']['native_sha']==y['receipt']['native_sha'] and x['carrier_end_sha']==y['carrier_end_sha'] and x['carrier_rng']==y['carrier_rng'])

def gather(core,docs,evidence,scope):
 for c,rd,meta in docs:
  rr=rd['rows'];target=core.encode_text(c['answer'])[0];assert rr and rr[0]['position']==0 and rr[0]['id']==c['id']
  for r in rr:
   pos=r['position'];event=r['event'] and r['native_eventful']
   if pos==0:
    if not event:return False
    y=target;terminal=False;corrective=False
   elif pos==1 and rr[0]['event'] and rr[0]['native_eventful'] and rr[0]['selected']==target and event:
    y=core.eos_token_id;terminal=r['selected']==y;corrective=not terminal
   else:continue
   k=(scope,c['id'],pos,r['x']['sha'],y)
   if k not in evidence:evidence[k]=dict(scope=scope,case_id=c['id'],phase=c['phase'],position=pos,source_pin=meta['source_pin'],target=y,x=r['x'],acquired_score_sha=r['scores_sha'],actual_selected=r['selected'],actual_prefix=rr[0]['selected'] if pos==1 else None,earned_prefix=pos==1,already_native_eos=terminal,corrective_eos=corrective)
 return True

def arrays(evidence):
 rows=list(evidence.values());return np.stack([unpack(z['x']).reshape(-1) for z in rows]),np.asarray([z['target'] for z in rows],dtype='i8')

def margins(W,evidence):
 X,y=arrays(evidence);out=[]
 for r,t in zip(X,y,strict=True):
  sc=torch.from_numpy(r.copy()).to(W)@W;own=float(sc[t]);sc[t]=-torch.inf;out.append(own-float(sc.max()))
 return out

def robust_fit(core,lex,session,bridge,A,B,D,fits,held,result,save,seed):
 m=session['memory'];dpin=state_hash(core);rp=rng_pin();t=clocks(core);cap=norm_delta(B,A);used=norm_delta(D,A);inc=cap-used
 result['robust_protocol']=dict(durations=[0,8],margin=MARGIN,max_rounds=MAX_ROUNDS,stock_cap=cap,base_D_used=used,increment_cap=inc,scope='FIT lexical0 + measured carrier8, historical actual A FIT, same-dose carrier lexical reference, actual intended-prefix corrective next EOS, no held until sealed')
 if inc<=0:result['robust_refused']='no_remaining_triangle_budget';save();return None,None
 try:trees,codecs=codecs_for(core)
 except ValueError as ex:result['robust_refused']='FIT_native_branch_capacity_refused:'+str(ex);save();return None,None
 # One actual stock anchor and frozen exact joint plan from D-rest. Never
 # retune a route against a later candidate or held outcome.
 q0=QualifiedPacket.issue(m,key(fits[0]['source']));ar=anchor(core,q0,m,codecs,HORIZON);result['robust_anchor']=ar;plans={};result['robust_plans']={}
 for c in fits:
  src=c['source']
  if src in plans:continue
  q=QualifiedPacket.issue(m,key(src))
  try:
   physical,joint=prepare(core,q,m,trees,codecs,ar,HORIZON);result['robust_plans'][src]=dict(support_plan=map_info(physical),joint_plan=serial(joint))
   if not joint['feasible']:result['robust_refused']='FIT_joint_preflight_refused:'+src;save();return None,None
  except ValueError as ex:result['robust_refused']='FIT_support_preflight_refused:'+src+':'+str(ex);save();return None,None
  plans[src]=(q,physical,joint)
 def panel(cases,fit):
  pin=state_hash(core);docs=[]
  for c in cases:
   q,physical,joint=plans[c['source']];tl=[]
   with route(core,lex,session,tl):lexical=observe(core,[c],fit)
   assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t and len(tl)==1 and tl[0]['source_pin']==q.packet.source_pin
   a=obtain_arm(core,lex,session,q,bridge,trees,codecs,physical,joint,'carrier_lexical',c,fit,None,pin,rp,t)
   ref=unpack(a['transport'][0]['stock_pole']) if a['status']=='complete' and qualified_receipt(a) and len(a['transport'])==1 else None
   b=obtain_arm(core,lex,session,q,bridge,trees,codecs,physical,joint,'measured',c,fit,ref,pin,rp,t)
   ok=exact_pair(a,b) and len(b['transport'])==1 and b['transport'][0]['meta'] is not None and b['transport'][0]['meta']['status']=='typed_physical_bridge'
   docs.append(dict(case=c,lexical0=lexical,lexical_transport=tl,carrier_lexical=a,measured=b,strict_current_measured=ok))
   if not ok:break
  return docs
 def add_panel(docs,evidence):
  if len(docs)!=len(fits) or not all(v['strict_current_measured'] for v in docs):return False
  return gather(core,[(v['case'],v['lexical0'],v['lexical_transport'][0]) for v in docs],evidence,'current_lexical0') and gather(core,[(v['case'],v['measured']['read'],v['measured']['transport'][0]['meta']) for v in docs],evidence,'current_measured8')
 evidence={}
 # Actual earlier A native acquisition rows: detached historical numeric
 # protection, not reissuing a factual current physical receipt.
 h=result['A_original_baseline'];hd=[]
 for c in fits[:2]:
  # This is actual native source-owned FIT; retain only complete historical chain.
  rep=next(v for v in h['report']['rows'] if v['case_id']==c['id'])
  if not rep['completed_correct']:result['robust_refused']='historical_A_FIT_not_complete';save();return None,None
  hd.append((c,dict(rows=[v for v in h['rows'] if v['id']==c['id']]),dict(source_pin=plans[c['source']][0].packet.source_pin)))
 assert gather(core,hd,evidence,'historical_A_FIT')
 init=panel(fits,True);result['robust_initial']=init
 if not add_panel(init,evidence):result['robust_refused']='missing_current_qualified_physical_FIT_or_first_event';result['robust_evidence']=list(evidence.values());save();return None,None
 result['robust_evidence']=list(evidence.values());result['robust_rounds']=[];save();print(seed,'robust_initial',len(evidence),flush=True)
 for i in range(MAX_ROUNDS):
  X,y=arrays(evidence);sol=solve(D.numpy(),X,y,cap=inc,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed);rr={k:v for k,v in vars(sol).items() if k!='candidate'};rr.update(index=i,panel=list(evidence.values()));result['robust_rounds'].append(rr);save();print(seed,'robust_solve',i,sol.status,sol.norm,flush=True)
  if sol.status!='fit_only_candidate':result['robust_refused']=sol.reason;break
  C=D.clone()
  if sol.columns:C[:,list(sol.columns)]=torch.from_numpy(sol.candidate.copy())
  nn=norm_delta(C,D);total=norm_delta(C,A);mar=margins(C,evidence);rr.update(actual_increment=nn,total_A_norm=total,candidate_sha=data_sha256(C),actual_margins=mar,candidate_columns_bytes=packed(C[:,list(sol.columns)].contiguous()))
  if nn>inc+1e-8 or total>cap+1e-8 or min(mar)<MARGIN:result['robust_refused']='represented_budget_or_margin';break
  set_projector(core,C);docs=panel(fits,True);rr['fit']=docs;n0=len(evidence);ok=add_panel(docs,evidence);rr['added_evidence']=len(evidence)-n0;rr['all_complete']=len(docs)==4 and all(v['lexical0']['report']['completed_correct']==1 and v['measured']['status']=='complete' and v['measured']['read']['report']['completed_correct']==1 for v in docs);rr['post_margins']=margins(C,evidence);result['robust_evidence']=list(evidence.values());save();print(seed,'robust_fit',i,rr['all_complete'],ok,min(rr['post_margins']),flush=True)
  if ok and rr['all_complete'] and min(rr['post_margins'])>=MARGIN:
   result['robust_seal']=dict(fit_only=True,held_candidates_not_tuned=True,candidate_sha=data_sha256(C),total_A_norm=total,increment=nn,columns=list(sol.columns),round=i);save();return C,(trees,codecs,plans)
  set_projector(core,D);assert state_hash(core)==dpin and rng_pin()==rp and clocks(core)==t
  if not ok:result['robust_refused']='post_candidate_physical_FIT_or_first_event';break
 else:result['robust_refused']='no_complete_native_FIT_invariance_within_fixed_rounds'
 set_projector(core,D);assert state_hash(core)==dpin;save();return None,None
