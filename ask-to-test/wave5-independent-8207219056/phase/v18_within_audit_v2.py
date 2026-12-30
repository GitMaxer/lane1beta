"""Independent streaming replay and strict matched temporal-dose path review.
No live organism; exact detached A W cloned for each replay from raw anchor.
"""
import argparse,base64,hashlib,json,math,gzip,inspect
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.spiking_language import _update_projector as native_update
from credit import sha as tensor_sha,PIN,RUNTIME
from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
from phase_error import contrast
from phase_sham import sham
from temporal_dose_v18 import ABS_TOL,REL_TOL,Slot,Actual
from strict_path_audit import Anchor,FrozenReference,Arm,paired
from v18_adapter import slot_for,canonical_slot,sha_obj
from within_owner_fields_v2 import ObservedParity
from stream_fields import stream_fingerprint,path_str
ARMS=('stock','slack_capped','phase_capped','sham_capped')
MATCH=ARMS[1:]
def req(v,m):
 if not v:raise RuntimeError(m)
def tol(t):return max(ABS_TOL,REL_TOL*t)
def decode(z):
 b=base64.b64decode(z['b64'],validate=True);req(hashlib.sha256(b).hexdigest()==z['sha256'],'exact raw FP32 bytes')
 a=np.frombuffer(b,dtype='<f4').reshape(z['shape']);req(np.isfinite(a).all(),'finite raw')
 return torch.from_numpy(a.copy())
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:
  for line in f:
   try:yield json.loads(line)
   except json.JSONDecodeError:break
def check_fields(folder,record,cache):
 ix=record['fields'];p=Path(folder)/ix['file'];stats={};timestamps={path_str([['index',str(z)]if type(z)is int else['str',z]for z in q['path']]):q for q in record.get('provenance',{}).get('observed_at',[])};seen=set();cache_leaf=None
 for k,r in stream_fingerprint(p,ix,stats,()):
  if k in timestamps:
   req(r['kind']=='str'and r['value']==timestamps[k]['value'],'exact actual UTC timestamp field witness');seen.add(k)
  if k==path_str([['str','core'],['str','_apical_episode_cache']]):cache_leaf=r
 req(seen==set(timestamps)and stats['raw_owner']==ix['raw_owner'],'complete raw field export and timestamp inventory')
 if cache and not cache['present'] and cache_leaf is not None:req(cache_leaf['kind']=='NoneType','actual cache absent in exported field tree')
 return stats
def cold_diff(folder,hist,cold):
 a=stream_fingerprint(Path(folder)/hist['file'],hist,{},());b=stream_fingerprint(Path(folder)/cold['file'],cold,{},())
 x=next(a,None);y=next(b,None);noncache=[];cache_count=0;ancestors=0
 while x is not None or y is not None:
  if y is None or(x is not None and x[0]<y[0]):k,A=x;B=None;x=next(a,None)
  elif x is None or y[0]<x[0]:k,B=y;A=None;y=next(b,None)
  else:k,A=x;_,B=y;x=next(a,None);y=next(b,None)
  if A==B:continue
  p=json.loads(k)
  if A is not None and B is not None and A['kind'] in ('dict','list','tuple') and A['kind']==B['kind'] and A.get('n')==B.get('n'):
   ancestors+=1;continue
  if p[:2]==[['str','core'],['str','_apical_episode_cache']]:cache_count+=1
  else:noncache.append(p)
 req(cache_count>0 and not noncache,'explicit cold export changed only derived cache subtree')
 return dict(cache_leaf_differences=cache_count,noncache_leaf_differences=noncache,changed_container_ancestors=ancestors,normalization_applied=False)
def audit(path,prior,fields_folder):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 req(runtime_source_sha256()==RUNTIME and hashlib.sha256(inspect.getsource(native_update).encode()).hexdigest()==PIN,'exact native runtime and rounded W writer for detached replay')
 cases={};decl={};owner=None;WA=None;W=None;start=anchor=terminal=None;arm=None;pending=None;cal=[];cal_digest=None;reference_anchor=None
 parity=ObservedParity(prior);parity_report=None;field_record=None;cache_record=None;cold_record=None;cold_restore=None
 records=defaultdict(list);states={};panels=defaultdict(list);checkpoints=[];training=defaultdict(list);writer_counts=Counter()
 qualifications={};first_prep={};targets=defaultdict(list);actual=defaultdict(list);pre_baseline=[];last_tick=None
 for r in read(path):
  stage=r['stage'];a=r.get('credit_arm','');parity.observe(r)
  if stage=='start':
   start=r;req(start['seed']==3679 and start['exposed3679_causal_localization'] and start['current_within_run_owner'] and start['historical_raw_owner_equality_required'] is False and start['shared_credit_source']=='222ecf8da2bfefef2aa0f13bc231c1d1cec9347c','fixed exposed source')
   cases={c['key']:c for c in r['cases']};decl={d['source_id']:d for d in r['source_declaration']}
   req(len(cases)==len(decl)==51 and set(cases)==set(decl) and len({tuple(c['prompt_ids'])for c in cases.values()})==51,'source inventory')
   for k,c in cases.items():
    d=decl[k];b=c['prompt'].encode()
    req(d['prompt']==c['prompt'] and d['split']==c['split'] and d['requested_role']==c['source_role'] and hashlib.sha256(b).hexdigest()==d['raw_sha256'],'literal source declaration')
    for o in d['occurrences']:req(b[o['start']:o['end']].decode()==o['literal'],'literal source spans')
    if k.startswith('B-'):req(c['response'] not in c['prompt'].lower() and c['response_ids'][0] not in c['prompt_ids'],'no badge target in source')
  elif stage=='A_checkpoint':checkpoints.append(r)
  elif stage=='raw_A_W':
   WA=decode(r['data']);req(WA.ndim==2 and WA.shape[1]==50257 and tensor_sha(WA)=='13375508fd599b27acc27036c0bca0ef9253be6b52358ad921b48457865d0487' and data_sha256(WA)==r['runtime_logical_sha']=='b38047bc7eb4a500edd5aa77322f7b1a88f28f99a7f2aee604ec4fbcdd9702fa','original raw acquired W anchor')
  elif stage=='historical_observed_parity':
   parity_report=r;observed=parity.result();req(all(r[k]==v for k,v in observed.items()),'independently verified original observed source/read/score receipt parity (not historical owner equality)')
  elif stage=='historical_field_export':field_record=r
  elif stage=='historical_cache_diagnostic':cache_record=r
  elif stage=='cold_cache_diagnostic':cold_record=r
  elif stage=='cold_cache_restored':cold_restore=r
  elif stage=='same_owner_anchor':
   anchor=r; req(parity_report and parity_report['all_observed_receipts_exact'] and parity_report['observed_W_parity'] and all(parity_report['observed_anchor_parity'].values()) and field_record and field_record['owner']==anchor['owner']==anchor['snapshot']==parity_report['actual_current_owner'] and anchor['historical_raw_owner_equality_claim'] is False and anchor['W']=='b38047bc7eb4a500edd5aa77322f7b1a88f28f99a7f2aee604ec4fbcdd9702fa' and anchor['clock']==960 and anchor['rng']=='1e439f50bf61c7c410655504252581dbf58180ab1040704807ca01c27a6b43cd','exact actual current acquired A/RNG anchor; no historical raw equality required')
   req(WA is not None,'raw exact W anchor captured')
  elif stage=='arm_start':
   arm=r['arm'];req(arm in ARMS and anchor and WA is not None and pending is None and r['owner']==anchor['owner']and r['clock']==960 and r['sidecar']==anchor['sidecar']and r['rng']==anchor['rng'],'exact same A owner/RNG/clock')
   W=WA.clone();last_tick=None;targets=defaultdict(list);actual=defaultdict(list);states[arm]=dict(start=r)
  elif stage=='train_query' and a and a not in first_prep:
   req(r['source_ids']==cases[r['key']]['prompt_ids'],'exact first native source BPE prep')
   first_prep[a]=sha_obj({k:v for k,v in r.items()if k!='credit_arm'})
  elif stage=='live_W':
   req(a==arm and W is not None and pending is None,'single pending actual W writer')
   i=len(records[a]);slot=slot_for(r,i,cases);ph=slot.phase
   ticks=r['ticks'];req(ticks and ticks==list(range(ticks[0],ticks[-1]+1)) and (last_tick is None or ticks[0]>last_tick),'actual contiguous chronological physical teacher slots')
   last_tick=ticks[-1]
   req(tensor_sha(W)==r['w_before'],'independent replay exact prewrite W')
   if r['scored']:
    x=decode(r['raw_prewrite_read']);e0=decode(r['raw_prewrite_error']);logits=decode(r['raw_prewrite_logits']);y=decode(r['actual_write_read'])
    err_check=-torch.softmax(logits,dim=0);err_check[r['actual_teacher_col']]+=1.;req(r['actual_teacher_col']==r['target'] and torch.equal(err_check,e0),'independent exact native score/softmax teacher credit')
    e=e0 if r['actual_write_error']is None else decode(r['actual_write_error'])
    req(x.shape==y.shape==(W.shape[0],) and e0.shape==e.shape==(50257,) and float(y.double().norm())<=float(x.double().norm())*(1+1e-6),'actual finite no amplified read')
    req(tensor_sha(x)==r['actual_input_sha'] and tensor_sha(e)==r['error_sha'] and tensor_sha(y)==r['candidate_sha'] and r['native_prewrite_W']==r['w_before'],'raw actual writer vector hashes')
    if a=='stock':req(torch.equal(x,y) and torch.equal(e,e0)and r['proposal'] is None,'calibration ordinary stock W direction')
    else:
     p=r['proposal'];req(p['certificate']['before']==r['w_before'] and p['certificate']['expected_after']==r['w_after'] and p['certificate']['rounded_norm']==r['applied_native_norm'] and p['certificate']['write_read_sha']==tensor_sha(y) and p['certificate']['error_sha']==tensor_sha(e) and 0<=p['scale']<=1,'actual prepared V18 certificate')
     if a=='slack_capped' or ph!='ONSET':req(torch.equal(e,e0),'ordinary unmodified error')
     else:
      h=r['phase_error'];req(abs(float(e.double().norm()/e0.double().norm())-1)<2e-6,'matched error norm')
      cosine=float(e0.double()@e.double()/(e0.double().norm()*e.double().norm()))
      req(abs(cosine-h['actual_cosine'])<2e-6 and h['actual_teacher_col']==r['target'] and h['actual_eos_col']==50256,'actual angle and teacher columns')
      if a=='phase_capped':
       desired,_=contrast(e0,r['target'],50256,ph);req(torch.equal(e,desired),'exact actual phase error candidate')
      else:
       desired,receipt=sham(e0,r['target'],50256,ph,r['lesson_id'],r['position'])
       req(torch.equal(e,desired)and h['actual_distractors']==receipt['actual_distractors'] and abs(cosine-h['matched_cosine'])<2e-6 and not ({r['target'],50256}&set(h['actual_distractors'])),'exact sparse SHA distractor tangent and actual angle sham')
       # Independently check tangent support outside the four fixed columns.
       residual=e.double()-h['matched_cosine']*e0.double();keep=torch.ones_like(residual,dtype=torch.bool);keep[h['actual_distractors']]=False
       req(float(residual[keep].norm())<=2e-6*float(e0.double().norm()),'independent sparse tangent support')
    _,applied=native_update(W,y,e,r['gain'],optimizer='sgd',weight_decay=0.)
    req(applied==r['applied_native_norm'],'independent exact native FP32 applied norm')
   else:
    req(r['applied_native_norm']==0 and r['w_before']==r['w_after'],'eventless no mutation')
   req(tensor_sha(W)==r['w_after'],'independent replay exact native W-after')
   if a=='stock':t=None;qual=True;mask=True
   else:
    c=cal[i];req(c['slot']==canonical_slot(slot),'exact independent stock teacher-slot source/order')
    t=.65*c['actual'];v=r['applied_native_norm']
    req(v<=t,'actual no per-slot overspend')
    targets[ph].append(t);actual[ph].append(v);tp=math.fsum(targets[ph]);ap=math.fsum(actual[ph])
    qs=t-v<=tol(t)and (t==0 or(r['scored']and v>0));qp=tp-ap<=tol(tp);mask=r['scored']==c['eventful'];qual=qs and qp
    d=r['dose'];req(d['target']==t and d['applied']==v and d['slot_qualified']==qs and d['prefix_qualified']==qp and d['event_mask_match']==mask and d['actual_ticks']==ticks and d['stock_ticks']==records['stock'][i]['ticks'] and d['physical_teacher_tick_match']==(ticks==records['stock'][i]['ticks']) and abs(d['target_prefix']-tp)<1e-10 and abs(d['actual_prefix']-ap)<1e-10,'independently verified slot/prefix actual ledger')
   q=dict(slot=canonical_slot(slot),target=t,actual=r['applied_native_norm'],eventful=r['scored'],qualified=qual,mask_match=mask,w_before=r['w_before'],w_after=r['w_after'],writer_receipt_sha=r['writer_receipt_sha'],ticks=ticks,prewrite=dict(scored=r['scored'],lesson_id=r['lesson_id'],position=r['position'],role=r['role'],target=r['target'],ticks=r['ticks'],W=r['w_before'],read=r.get('raw_prewrite_read',{}).get('sha256'),error=r.get('raw_prewrite_error',{}).get('sha256'),logits=r.get('raw_prewrite_logits',{}).get('sha256')))
   records[a].append(q);pending=q
  elif stage=='writer' and a:
   z=r['receipt'];req(a==arm and pending is not None and sha_obj(z)==pending['writer_receipt_sha'] and z['w_before']==pending['w_before'] and z['w_after']==pending['w_after'] and z['w_applied']==pending['actual'] and z['scored']==pending['eventful'],'actual native teacher/writer lineage')
   pending=None;writer_counts[a]+=1
  elif stage=='calibration_end':
   req(a=='stock' and len(records[a])==writer_counts[a]==192 and pending is None,'complete independent stock calibration')
   cal=r['reference'];reference_anchor=r['reference_anchor']
   roster=tuple(sorted(hashlib.sha256(c['prompt'].encode()).hexdigest()for k,c in cases.items()if k.startswith('B-')and c['split']=='train'))
   req(reference_anchor['owner']==anchor['owner']and reference_anchor['raw_W_sha']==tensor_sha(WA) and reference_anchor['clock']==960 and reference_anchor['rng']==anchor['rng'] and reference_anchor['bank']==anchor['bank'] and reference_anchor['sidecar']==anchor['sidecar'] and reference_anchor['sidecar_sha']==anchor['sidecar_sha'] and reference_anchor['epoch']==anchor['epoch'],'actual stock calibration anchor and sidecar provenance')
   cal_digest=sha_obj(dict(reference=cal,physical_ticks=[q['ticks']for q in records['stock']],anchor=reference_anchor,train_sources=roster,fraction=.65,abs_tol=ABS_TOL,rel_tol=REL_TOL))
   req(cal_digest==r['reference_sha'],'independently verified immutable stock calibration digest')
   req(len(cal)==192 and all(x['slot']==q['slot'] and x['actual']==q['actual'] and x['eventful']==q['eventful']and x['audit_sha']==q['writer_receipt_sha']for x,q in zip(cal,records[a])),'independent stock exact reference')
  elif stage=='dose_terminal':
   q=records[a];req(len(q)==writer_counts[a]==192 and pending is None,'complete actual 192 slots')
   qual=all(x['qualified']for x in q);mask=all(x['mask_match']for x in q)
   req(qual==r['qualified'] and mask==r['event_mask_match'] and r['reference_sha']==cal_digest,'strict independent complete path gates')
   qualifications[a]=dict(qualified=qual,event_mask_match=mask,failed_slots=sum(not x['qualified']for x in q),event_mismatches=sum(not x['mask_match']for x in q),physical_teacher_tick_mismatches=sum(x['ticks']!=records['stock'][i]['ticks']for i,x in enumerate(q)),actual_by_phase={ph:math.fsum(x['actual']for x in q if x['slot']['phase']==ph)for ph in ('ONSET','STOP')})
  elif stage=='arm_restored':
   req(r['arm']==arm and pending is None and r['owner']==anchor['owner']and r['clock']==960 and r['bank']==anchor['bank']and r['sidecar']==anchor['sidecar'] and r['rng']==anchor['rng'],'exact restored acquired owner/RNG/clock/bank')
   states[arm]['restored']=r;W=None;arm=None
  elif stage=='panel':
   for rr,receipt in zip(r['ranks'],r['receipts']):
    b=base64.b64decode(rr['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4')
    req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==rr['score_f32_sha256'],'actual full score')
    if rr['eventful']:req(int(v.argmax())==rr['winner']==receipt['argmax'],'actual native winner')
   want=r['expected'];x=r['actual'];c=cases[r['key']]
   if want is not None:req(r['exact']==(x['decision_ids']==want and x['learned_eos'] and x['eventless_decisions']==0 and x['observed_output'].strip()==c['response']),'native exact learned EOS')
   if r['tag']=='negative':req(not any(z['stage']=='scoped_selected_row' and z['authority']for z in r['scoped']),'negative authority')
   phys=[z['tick']for z in r['events']if z['stage']=='physical'];req(len(phys)==x['physical_ticks']and (not phys or phys==list(range(phys[0],phys[0]+len(phys)))),'actual panel physical ticks')
   panels[(a,r['tag'])].append(dict(key=r['key'],exact=r['exact'],eventful=r['ranks'][0]['eventful'],immediate_eos=x['immediate_eos'],actual=x['decision_ids'],expected=want,physical_ticks=x['physical_ticks']))
  elif stage=='training':training[a].append(r)
  elif stage=='arm_terminal':
   req(a==arm and len(panels[(a,'final-A')])==len(panels[(a,'final-B')])==24 and len(panels[(a,'negative')])==3,'complete free A/B/negative inventory')
   states[a]['terminal']=r
  elif stage=='terminal':terminal=r
 out=dict(terminal=terminal,source_verified=bool(start),A_checkpoints=checkpoints,arms={},historical_observed_parity=parity_report,raw_score_panels={f'{a}:{tag}':dict(n=len(v),exact=sum(x['exact'] is True for x in v),eventful=sum(x['eventful']for x in v),immediate_eos=sum(x['immediate_eos']for x in v),physical_ticks=sum(x['physical_ticks']for x in v))for (a,tag),v in panels.items()})
 if field_record:
  out['historical_fields']=check_fields(fields_folder,field_record,cache_record['actual']if cache_record else None)
  req(out['historical_fields']['raw_owner']==field_record['owner'],'independent full actual historical current owner field export')
 if cold_record:
  out['cold_cache_diagnostic']=dict(status=cold_record['status'])
  if cold_record['status']=='COLD_FIELD_EXPORT_COMPLETE':
   st=check_fields(fields_folder,cold_record,cold_record['cache_after'])
   req(st['raw_owner']==cold_record['cold_raw_owner'] and field_record['owner']==cold_record['raw_historical_owner'] and cold_restore and cold_restore['owner']==field_record['owner'],'exact historical and cold raw field indices and restored actual owner')
   out['cold_cache_diagnostic'].update(fields=st,diff=cold_diff(fields_folder,field_record['fields'],cold_record['fields']),raw_owner_restored=True)
 for a,q in records.items():out['arms'][a]=dict(slots=len(q),replayed_native_writer_slots=writer_counts[a],states=states.get(a),qualifications=qualifications.get(a),first_unqualified=next((x for x in q if not x['qualified'] or not x['mask_match']),None))
 if terminal and terminal['status']=='COMPLETE':
  req(len(cal)==192 and all(len(records[a])==writer_counts[a]==192 and len(training[a])==3 and sum(x['physical_ticks']for x in training[a])==960 and 'restored'in states[a]for a in ARMS),'complete exact four arm training trajectories')
  req(len(training[''])==3 and len(panels[('','post-A-96')])==24 and all(x['exact'] for x in panels[('','post-A-96')]),'exact ordinary acquired A')
  qual=all(qualifications[a]['qualified']for a in MATCH);mask=all(qualifications[a]['event_mask_match']for a in MATCH)
  # Pairwise slot/phase prefix equivalence follows same no-overspend targets;
  # check explicit between-arm spread too.
  phase_prefix=defaultdict(lambda:defaultdict(list))
  all_pairwise=True
  for i in range(192):
   ph=cal[i]['slot']['phase'];t=.65*cal[i]['actual'];vals=[records[a][i]['actual']for a in MATCH]
   all_pairwise &= max(vals)-min(vals)<=tol(t)
   for a,v in zip(MATCH,vals):phase_prefix[ph][a].append(v)
   pvals=[math.fsum(phase_prefix[ph][a])for a in MATCH];pt=math.fsum(.65*x['actual']for x in cal[:i+1] if x['slot']['phase']==ph)
   all_pairwise &= max(pvals)-min(pvals)<=tol(pt)
  first=records['stock'][0]['prewrite'];first_match=first['scored'] and all(records[a][0]['prewrite']==first for a in MATCH);ticks_match=all(qualifications[a]['physical_teacher_tick_mismatches']==0 for a in MATCH)
  req(terminal['first_B_prewrite_exact_match']==first_match and terminal['all_physical_teacher_ticks_match']==ticks_match,'exact initial B and tick-envelope audit')
  # Independently rewalk actual authenticated rows using engineering/performance's
  # immutable P18 companion, not its self-generated fixture metadata.
  pa=Anchor(anchor['owner'],tensor_sha(WA),anchor['clock'])
  def p_rows(a):
   q=records[a];return tuple(Actual(Slot(**x['slot']),x['eventful'],x['actual'],x['ticks'][0]-1,x['ticks'][-1],x['w_before'],x['w_after'],int(x['eventful']),x['writer_receipt_sha'])for x in q)
  sl=tuple(Slot(**x['slot'])for x in cal);windows=lambda a:tuple(tuple(x['ticks'])for x in records[a])
  pref=FrozenReference(pa,pa,sl,p_rows('stock'),windows('stock'),tuple(sorted(hashlib.sha256(c['prompt'].encode()).hexdigest()for k,c in cases.items()if k.startswith('B-')and c['split']=='train')))
  paudit=paired(pref,pref.digest,tuple(Arm(pa,pa,p_rows(a),windows(a),pref.digest)for a in MATCH))
  req(paudit['matched_W_path_and_event_mask']==(qual and mask and all_pairwise)and paudit['matched_observed_teacher_tick_path']==ticks_match,'independent P18 immutable companion consistency')
  out['P18_companion']=dict(reference_sha=paudit['reference_sha'],matched_W_path_and_event_mask=paudit['matched_W_path_and_event_mask'],matched_observed_teacher_tick_path=paudit['matched_observed_teacher_tick_path'],qualified_W_and_observed_tick_path=paudit['qualified_W_and_observed_tick_path'])
  prep_match=len(first_prep)==4 and all(v==first_prep.get('stock')for v in first_prep.values())
  req(terminal['first_B_prep_exact_match']==prep_match and terminal['first_B_prep']==first_prep,'first actual native prep source q/pole/physical receipt exact')
  strict=qual and mask and all_pairwise and first_match and prep_match
  req(terminal['strict_path_qualified']==strict,'runner and independent exact path gate')
  out.update(all_doses_qualified=qual,all_event_masks_match=mask,pairwise_path_qualified=all_pairwise,first_B_prewrite_exact_match=first_match,first_B_prep_exact_match=prep_match,all_physical_teacher_ticks_match=ticks_match,strict_path_qualified=strict)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,default=Path(__file__).with_name('run3679')/'fresh3679.jsonl');p.add_argument('--fields',type=Path);a=p.parse_args()
 d=audit(a.input,a.prior,a.fields or a.input.parent/'fields');a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print('status',d['terminal'],'strict_path_qualified',d.get('strict_path_qualified'))
