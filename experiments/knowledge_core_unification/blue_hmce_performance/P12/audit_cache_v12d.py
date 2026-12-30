#!/usr/bin/env python3
"""Independent actual V12d cache portability diagnostic, no owner, low memory."""
from pathlib import Path
import argparse,base64,collections,datetime,hashlib,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];PERF=ROOT/'blue_hmce_performance';PIN=Path(__file__).with_name('V12D_SOURCE_PINS_FROZEN.json')
sys.path[:0]=[str(PERF/'P10'),str(PERF/'P11')]
from stream_fields import (verify_one,compare_files,stream_fingerprint,allowed_path,path_str,file_sha,primitive,req,sha,canon)
from audit_v14_stock import (native_sha,tensor_native_sha,tensor,tensors,ASCII_BPE,prefix_read)
ARMS=('bare_A','bare_B','passive_original_no_reencode')
DEPS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')
FLAGS=('cache_present','admission_present','cache_identity','readout_identity','same_pid','same_threshold','same_device','same_query','same_current_memory_stamp','same_receipt','same_source_objects')
EOS=50256
def digest(s):return isinstance(s,str)and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def qbytes(q):
 b=base64.b64decode(q['b64'],validate=True);req(len(b)==256 and q['shape']==[64] and q['dtype']in ('float32','torch.float32')and sha(b)==q['sha'] and np.isfinite(np.frombuffer(b,dtype='<f4')).all(),'actual cache query key bytes')
 return b
def stamp_tuple(s):
 req(len(s)==6 and tuple(x[0]for x in s)==DEPS,'six actual native stamp dependencies')
 out=[]
 for x in s:
  if len(x)==2:req(x[1]is None,'absent dependency stamp');out.append((x[0],None));continue
  req(len(x)==6 and all(type(x[i])is int and x[i]>=0 for i in (1,2,5))and isinstance(x[3],list)and all(type(i)is int and i>=0 for i in x[3])and isinstance(x[4],str),'actual native memory stamp tuple schema')
  out.append((x[0],x[1],x[2],tuple(x[3]),x[4],x[5]))
 return tuple(out)
def cache_obj(payload,stamp):
 if payload is None:req(stamp is None,'empty cache no historical stamp');return None
 q=payload['query'];req(q['dtype']=='torch.float32','historical native cache key dtype')
 req(payload['pole_idx'] is None or type(payload['pole_idx'])is int,'actual cache row value')
 req(isinstance(payload['trace'],list)and all(type(i)is int for i in payload['trace'])and isinstance(payload['trace_status'],str),'actual cache trace/status')
 return dict(key=(q['dtype'],tuple(q['shape']),qbytes(q)),memory_stamp=stamp_tuple(stamp),pole_idx=payload['pole_idx'],resonance=payload['resonance'],trace=payload['trace'],trace_status=payload['trace_status'])
def cache_raw(payload,stamp):return native_sha(cache_obj(payload,stamp))
def dep_check(dep):
 st=stamp_tuple(dep['raw_memory_stamp']);d=dep['dependencies'];req(set(d)==set(DEPS) and native_sha(d)==dep['content_sha'],'actual six dependency content map native digest')
 for x in st:
  z=d[x[0]]
  if z is None:req(len(x)==2,'actual absent dependency')
  else:req(len(x)==6 and z['shape']==list(x[3]) and z['dtype']==x[4]and digest(z['content_sha']),'actual dependency content fingerprint/stamp dtype shape')
 req(type(dep['threshold'])in (int,float)and math.isfinite(dep['threshold']),'actual finite native threshold')
 return st
def proof_check(p,q,dep=None):
 f=p['flags'];req(set(f)==set(FLAGS)and all(type(x)is bool for x in f.values())and p['hit_expected']==all(f.values()),'actual independent conjunction of cache admission predicates')
 payload=p['cache_payload'];stamp=p['historical_memory_stamp'];req(cache_raw(payload,stamp)==p['cache_raw_sha'],'independent exact native raw cache dict reconstruction')
 req(f['cache_present']==(payload is not None),'actual cache existence')
 req(f['same_query']==bool(payload is not None and qbytes(payload['query'])==qbytes(q)and payload['query']['shape']==q['shape']),'actual cache query equality predicate')
 req(f['same_current_memory_stamp']==bool(payload is not None and stamp==p['live_memory_stamp']),'actual cache live memory stamp equality predicate')
 req(type(p['owner_pid'])is int and type(p['native_feedback_enabled'])is bool and digest(p['dependency_content_sha']),'actual cache observer context')
 if dep is not None:req(p['dependency_content_sha']==dep['content_sha'] and p['live_memory_stamp']==dep['raw_memory_stamp']and p['threshold']==dep['threshold'],'actual live dependency and proof join')
 if not f['admission_present']:req(not any(f[k]for k in ('cache_identity','readout_identity','same_pid','same_threshold','same_device','same_receipt','same_source_objects')),'actual absent live admission cannot satisfy dependent predicates')
 return f
def cache_call(r):
 req(r['stage']=='apical_cache_call'and r['fixture']is False and r['output_authority']is False,'actual native cache observer; no output authority')
 q=r['query'];dep=r['dependencies'];dep_check(dep);b=r['before'];a=r['after'];proof_check(b,q,dep);proof_check(a,q,dep);ret=r['returned_payload'];req(sha(canon(ret))==r['returned_semantic_sha'],'actual returned semantic payload SHA')
 hits=r['actual_resolve_results'];n=r['actual_resolve_calls'];req(n==len(hits),'actual resolver call/results inventory')
 if b['native_feedback_enabled']:
  req(n==(0 if b['hit_expected']else 1)and a['hit_expected']and ret==a['cache_payload']and qbytes(ret['query'])==qbytes(q),'actual cache hit/miss and exact returned query/payload')
  if n:
   row,score=hits[0];req(row==ret['pole_idx']and score==ret['resonance'],'actual native resolver selected row and resonance')
   nr=dep['dependencies']['w_ca3_attractors']['shape'][0]
   if row is None:req(ret['trace']==[] and ret['trace_status']==('no_poles'if nr==0 else'below_resonance_threshold'),'actual no-pole trace status')
   else:req(0<=row<nr,'actual resolved physical row within live bank')
  else:req(b['cache_raw_sha']==a['cache_raw_sha']and b['cache_payload']==a['cache_payload'],'actual cache hit unchanged bytes')
 else:req(ret is None and not hits and n==0 and b==a,'disabled native feedback no lookup')
 return dict(query=q,dependency_content=dep['content_sha'],threshold=dep['threshold'],expected_hit=b['hit_expected'],actual_resolve_calls=n,actual_resolve_results=hits,returned_semantic_sha=r['returned_semantic_sha'],feedback_enabled=b['native_feedback_enabled'])
def call_sequence(rows):
 req(rows and [r['call']for r in rows]==list(range(1,len(rows)+1)),'actual ordered cache calls')
 z=[cache_call(r)for r in rows]
 return dict(signature=sha(canon(z)),calls=len(z),hits=sum(x['expected_hit']and x['feedback_enabled']for x in z),recomputes=sum(x['actual_resolve_calls']for x in z),payload_changes=sum(r['before']['cache_payload']!=r['after']['cache_payload']for r in rows),content_change_boundaries=sum(a['dependencies']['content_sha']!=b['dependencies']['content_sha']for a,b in zip(rows,rows[1:])),query_change_boundaries=sum(a['query']['sha']!=b['query']['sha']for a,b in zip(rows,rows[1:])),details=z)
def invalidation(c,old=None):
 req(c['raw_cache_after']==native_sha(None)and c['exact_dependency_content_unchanged']and c['raw_state_equality_claim']is False and type(c['removed_live_owner_proof'])is bool,'explicit disposable cache clear only, no raw state equality')
 if old is not None:req(c['raw_cache_before']==old['cache_raw_sha']and c['historical_payload']==old['cache_payload'],'actual cache invalidation prior historical payload exact')
def historical(z):
 dep=z['live_dependencies'];dep_check(dep);q=z['semantic']['query'];p=z['live_proof'];proof_check(p,q,dep)
 req(z['raw_cache_sha']==cache_raw(z['semantic'],z['historical_stamp'])==p['cache_raw_sha']and z['semantic']==p['cache_payload'] and z['historical_stamp']==p['historical_memory_stamp'],'actual raw post-training cache and live proof')
 return dict(raw_cache_sha=z['raw_cache_sha'],semantic=z['semantic'],historical_stamp=z['historical_stamp'],live_dependencies=dep,live_proof=p)
def direct_probe(r,post,hist):
 old=r['historical_before'];q=hist['semantic']['query'];proof_check(old,q)
 req(not old['hit_expected']and old['cache_raw_sha']==hist['raw_cache_sha']and old['cache_payload']==hist['semantic'],'restored historical payload exact but no live authentication')
 mode=r['mode'];cold=r['explicit_invalidation'];req(mode in ('historical_restored','explicit_cold')and bool(cold)==(mode=='explicit_cold'),'actual historical vs explicit cold mode')
 if cold:invalidation(cold,old)
 calls=r['actual_calls'];a=call_sequence(calls);req(len(calls)==2 and [z['actual_resolve_calls']for z in calls]==[1,0]and calls[0]['returned_payload']==calls[1]['returned_payload']==r['recomputed_payload']and a['signature']==r['semantic_call_sha']and qbytes(calls[0]['query'])==qbytes(q),'actual first miss and second exact hit same historical query')
 req(calls[0]['before']['cache_raw_sha']==(native_sha(None)if cold else hist['raw_cache_sha'])and calls[0]['dependencies']['content_sha']==hist['live_dependencies']['content_sha'] and calls[1]['dependencies']['content_sha']==calls[0]['dependencies']['content_sha'],'actual cold vs history cache/dependency proof')
 req(r['historical_payload_changed_on_recompute']==(old['cache_payload']!=r['recomputed_payload']) and r['raw_owner_after_probes']['W']==post['W']and r['raw_owner_after_probes']['tick']==post['tick']and r['raw_owner_after_probes']['updates']==post['updates'],'direct cache diagnostic no W/tick/update change')
 # Post restore is internal guard, later arm terminal raw owner is independently present.
 return dict(mode=mode,sequence=a,historical_payload_changed=r['historical_payload_changed_on_recompute'],recomputed_payload=r['recomputed_payload'],raw_owner_after_probes=r['raw_owner_after_probes'])
def f32(r,key,n):
 b=base64.b64decode(r[key+'_b64'],validate=True);x=np.frombuffer(b,dtype='<f4');req(sha(b)==r[key+'_sha']and x.shape==(n,)and np.isfinite(x).all(),'actual native teacher score/read hash');return x
def training(rows,arm,probe,start,post):
 wr=[r for r in rows if r.get('arm')==arm and r['stage']=='writer'];cr=[r for r in rows if r.get('arm')==arm and r['stage']=='native_pair_credit'];ts=[r for r in rows if r.get('arm')==arm and r['stage']=='training']
 req(len(wr)==8 and len(cr)==4 and len(ts)==1,'actual complete teaching inventory')
 t=ts[0];m=post['raw_training_parity'];req(t['wave']==1 and t['lessons']==[r['key']for r in probe] and t['start_tick']==start['tick'] and t['physical_ticks']==40 and t['end_tick']==post['owner']['tick']==40 and t['scored']==8 and t['eventless']==0 and t['native']==m['native']=={'dendritic':8,'hippocampal':4,'sll':8}and m['ticks']==40,'actual identical native training schedule/dose')
 out=[];previous=start['W']
 for i,s in enumerate(probe):
  k=s['key'];lesson=f'wave1-{i}-{k}';targets=s['response_ids']+[EOS];c=cr[i];req(c['lesson_id']==lesson and len(c['actual'])==2,'actual source pair credit')
  for j,target in enumerate(targets):
   x=wr[2*i+j]['receipt'];y=c['actual'][j];req(x['lesson_id']==lesson and x['position']==j and x['teacher_target']==target and x['scored']and x['loss_status']==y['loss_status']=='scored'and y['target_position']==j and y['target_token_id']==target and y['prefix_ids']==targets[:j]and y['pair_id']==c['pair_id']and y['mesh_event_available'],'actual native teacher positions and prefix')
   d=dict(shared={k:x[k]for k in ('lesson_id','loss_status','position','scored','teacher_target','w_applied')},actual_credit=y)
   if arm=='passive_original_no_reencode':
    read=f32(x,'teacher_read',516);sc=f32(x,'scores',50257);req(x['source']==k and x['source_sha']==s['raw_sha']and x['candidate_status']=='passive_unmodified_native_writer' and x['w_before']==previous==x['delta_certificate']['before'] and x['w_after']==x['delta_certificate']['expected_after'] and x['w_applied']==x['actual_delta_norm']and abs(x['delta_certificate']['rounded_norm']-x['w_applied'])<=2e-6,'actual stock passive writer delta chain')
    req(int(np.argmax(sc))==y['predicted_before_update']and x['score_count']==50257 and x['target_col']==target and float(sc[target])==x['target_score']and float(sc.max())==x['top_score']and int((sc>sc[target]).sum())+1==x['target_rank']and sha(canon({k:v for k,v in x.items()if k!='receipt_sha'}))==x['receipt_sha'],'actual native observed score/target/read and receipt hash')
    req(x['ticks']==list(range(i*10+3+j*4,i*10+7+j*4)),'actual teacher physical ticks')
    previous=x['w_after'];d['observed']={k:x[k]for k in ('teacher_read_sha','scores_sha','error_sha','raw_gain','raw_dose','w_before','w_after','delta_certificate','actual_delta_norm','teacher_error','target_rank','target_score','top_score','ticks','actual_phase','temporal_applied','mesh_applied')}
   out.append(d)
 if arm=='passive_original_no_reencode':req(previous==m['W'],'actual final W chain')
 req(m['pair_credit']==[r['actual']for r in cr]and m['W']==post['owner']['W']and m['raw_owner']==post['owner']['owner'],'actual native training summary/owner join')
 return dict(positions=out,training=t,credits=cr)
def free_panel(r,source,post,hist,bpe):
 p=r['panel'];a=p['actual'];events=p['events'];ranks=p['ranks'];recs=p['receipts'];before=p['owner_before'];after=p['owner_after'];mode=r['mode'];req(p['source']==source['key']and before==after and before['W']==post['W']and before['tick']==post['tick']and before['updates']==post['updates'],'actual complete free native raw owner/W/tick/update rollback')
 if mode=='historical_restored':req(before==post and 'invalidation'not in r,'actual historical full raw owner before read')
 else:req(mode=='explicit_cold'and before['owner']!=post['owner'],'actual cold raw owner different');invalidation(r['invalidation']);req(r['invalidation']['raw_cache_before']==hist['raw_cache_sha']and r['invalidation']['historical_payload']==hist['semantic'],'actual disposable explicit cold starts from exact historical cache')
 raw=[e for e in events if e['stage']=='raw_query'];selected=[e for e in events if e['stage']=='selected_query'];prep=[e for e in events if e['stage']=='preparation']
 req(len(raw)==len(selected)==1 and raw[0]['prompt']==source['prompt'] and prep and prep[0]['q']['sha256']==selected[0]['q']['sha256'],'actual independent raw query and selected/prep join')
 frames=[e for e in events if e['stage']=='physical'];ticks=a['physical_ticks'];req(len(frames)==ticks and [e['tick']for e in frames]==list(range(before['tick']+1,before['tick']+ticks+1))and all(e['before']==e['tick']-1 for e in frames),'actual physical frames/ticks')
 count=tensors(events);req(count>0,'actual native tensor payload evidence')
 req(len(ranks)==len(recs)==len(a['raw_decisions']) and 0<len(ranks)<=2 and a['observed_receipt_sha256']==native_sha(recs),'actual native rank/receipt hash inventory')
 vocab=native_sha(list(range(50257)));req(a['observed_vocab_order_sha256']==vocab and a['native_surface_verified']is True,'actual full native vocabulary order/surface')
 decisions=[];surface=[];terminal=None;distribution=0;extra_windows=0;extra_ticks=0
 for i,(x,y,z)in enumerate(zip(ranks,recs,a['raw_decisions'])):
  req(terminal is None and x['position']==y['position']==z['position']==i and x['prefix']==y['prefix']==decisions and x['target']is None and x['rank']is None and x['nll']is None,'actual no teacher full-vocab prefix')
  b=base64.b64decode(x['score_f32_b64'],validate=True);sc=np.frombuffer(b,dtype='<f4');req(sha(b)==x['score_f32_sha256']and sc.shape==(50257,)and np.isfinite(sc).all()and x['full_vocabulary_count']==y['vocabulary']==z['vocabulary']==50257 and y['vocabulary_sha256']==vocab,'actual full FP32 vocab scores')
  req(x['eventful']==y['eventful']==z['eventful']and y['raw_eos']==z['raw_eos']and y['argmax']==z['argmax'],'actual native decision/raw EOS join')
  ft=[f['tick']for f in frames if not f['prep']and f['position']==i];req(ft==y['physical_frame_ticks'] and ft==list(range(y['tick_before']+1,y['tick_after']+1)),'actual native decoder physical window')
  distribution+=y['tick_after']-y['tick_before'];ws=y['windows'];req(ws and len(ws)<=2 and sum(w['actual_ticks']for w in ws)==len(ft),'actual bounded native recovery windows');extra_windows+=len(ws)-1;extra_ticks+=sum(w['actual_ticks']for w in ws[1:])
  if y['eventful']:
   w=int(np.argmax(sc));req(w==x['winner']==y['argmax']==z['selected']and z['status']=='selected_by_search','actual full-vocab argmax commit')
   reads=[e['read']for e in events if e['stage']=='decoder_component'and e['pos']==i and e['prefix']==decisions];req(any(tensor_native_sha(tensor(q),q['shape'],q['dtype'])==x['feature_sha256']for q in reads),'actual decoder read exact native feature digest')
   decisions.append(w)
   if w==EOS:terminal='learned_eos'
   else:surface.append(w)
  else:req(x['winner']is None and y['argmax']is None and z['selected']is None and z['status']=='no_mesh_event','actual eventless no commit');terminal='no_mesh_event'
  if terminal is not None:req(i==len(ranks)-1,'actual terminal final rank')
 if terminal is None:req(len(ranks)==2,'actual bounded token budget');terminal='token_budget'
 req(decisions==a['decision_ids']and surface==a['surface_ids']and len(decisions)==a['decision_count']and a['observed_output'].strip()==bpe.decode(surface).strip()and a['finish_reason']==terminal and a['learned_eos']==(terminal=='learned_eos')and a['eventless_decisions']==sum(not x['eventful']for x in ranks),'actual native surface/termination')
 rec=a['declared_recovery'];req(rec['enabled']and rec['extra_windows_per_silent_token_cap']==1 and rec['extra_windows_used']==extra_windows and rec['extra_ticks_used']==extra_ticks and a['observed_distribution_ticks']==distribution,'actual recovery/tick accounting')
 c=call_sequence(p['cache_calls']);req(c['signature']==p['cache_semantic_call_sha'],'actual scoped cache semantic signature (not raw parity normalization)')
 first=p['cache_calls'][0];req(first['before']['cache_raw_sha']==(hist['raw_cache_sha']if mode=='historical_restored'else native_sha(None)) and not first['before']['hit_expected'],'actual first free cache history/cold no authority')
 sig=sha(canon({k:p[k]for k in ('actual','ranks','receipts','events')}));req(sig==p['raw_native_signature'],'exact full actual native physical/output parity signature, no waiver')
  # Actual native context uses syntax_query (Flat lines3050–3114), a derived q not necessarily identical to raw cap decoder q. Preserve actual exact bytes and same-source pair comparison; no reconstructed syntax drive.
 cap_q={e['q']['sha256']for e in events if e['stage'] in ('selected_query','decoder_component','preparation')};cap_equal=sum(z['query']['sha']in cap_q for z in p['cache_calls'])
 return dict(source=source['key'],mode=mode,owner_before=before,owner_after=after,ticks=ticks,full_scores=len(ranks),eventful=sum(x['eventful']for x in ranks),decisions=decisions,raw_native_signature=sig,cache=c,tensor_count=count,cache_query_raw_cap_equal=cap_equal)
def classify(diff):
 rows=[]
 for z in diff['non_timestamp_differences']:
  p=z['path'];valid=False
  if len(p)==7 and p[:4]==['core','_apical_episode_cache','memory_stamp','items']and type(p[4])is int and 0<=p[4]<len(DEPS)and p[5]=='items'and p[6]in (1,2,5):
   a,b=z['a'],z['b'];valid=a is not None and b is not None and a['kind']==b['kind']=='int';label={1:'python_identity',2:'tensor_data_ptr',5:'tensor_version'}[p[6]]
   rows.append(dict(path=p,dependency=DEPS[p[4]],slot=label,classified_historical_admission_metadata=valid,a=None if a is None else a.get('value'),b=None if b is None else b.get('value')))
  else:rows.append(dict(path=p,classified_historical_admission_metadata=False))
 return dict(rows=rows,only_reviewed_apical_stamp_slots=all(z['classified_historical_admission_metadata']for z in rows),count=len(rows),raw_parity_waived=False)
def field_scan(path,ix,stats,allow,selected):
 for k,v in stream_fingerprint(path,ix,stats,allow):
  p=json.loads(k)
  if p and p[-1][0]=='str' and p[-1][1]in (*DEPS,'apical_min_resonance','_apical_episode_cache'):
   selected.append(dict(path=p,record=v))
  yield k,v
def diff_verify(a,b,allowed,reported):
 d=merge_diff(a,b,set(allowed))
 for k,v in d.items():
  expected=Acc()
  for row in reported[k]:expected.put(row)
  req(v['n']==expected.n and v['sha256']==expected.h.hexdigest(),'actual reported typed leaf diff '+k)
 req(reported['exact_non_timestamp_fields']==(d['non_timestamp_differences']['n']==0),'raw strict leaf outcome')
 return d

def exported_cache_merkle(x):
 if type(x)is tuple:x={'__sequence__':'tuple','items':list(x)}
 if type(x)is dict:return sha(canon(['dict',[[['str',k],exported_cache_merkle(v)]for k,v in sorted(x.items(),key=lambda z:canon(['str',z[0]]))]]))
 if type(x)is list:return sha(canon(['list',[exported_cache_merkle(v)for v in x]]))
 return native_sha(x)
def validate_dep_leaves(targets,hist):
 # Match the exact live dendritic_plateau_readout dependency tensor bytes
 # to the matching post-training exported branch. No reconstructed tensor content.
 out={}
 for name in DEPS:
  z=hist['live_dependencies']['dependencies'][name]
  candidates=[r for r in targets if r['path'][-1][1]==name and r['record']['kind']=='tensor' and any(t==['str','dendritic_plateau_readout']for t in r['path'])]
  req(len(candidates)==1,'exact unique dendritic plateau dependency leaf '+name);x=candidates[0];req(x['record']['sha']==z['content_sha']and x['record']['dtype']==z['dtype']and x['record']['shape']==z['shape'],'actual live dependency and full exported tensor leaf SHA '+name);out[name]=x
 cache=[r for r in targets if r['path']==[['str','core'],['str','_apical_episode_cache']]];req(len(cache)==1 and cache[0]['record']['sha']==exported_cache_merkle(cache_obj(hist['semantic'],hist['historical_stamp'])),'actual historical raw cache payload and complete exported subtree Merkle');out['historical_cache_export']=cache[0]
 return out
# Explicitly import independent P10 streaming functions with pinned dependency SHA.
from stream_fields import merge_diff,Acc
def run(raw,folder,vocab,prior_v12c=None):
 rows,prefix=prefix_read(raw)
 if not rows:return dict(prefix=prefix,completed=[],terminal=None)
 start=rows[0];req(start['stage']=='start'and start['seed']==3601 and tuple(start['arms'])==ARMS and start['owner']['tick']==start['owner']['updates']==0,'fixed exact V12d initial owner protocol')
 pins=json.loads(PIN.read_text());req(start['pins']==pins and all(sha((ROOT/k).read_bytes())==v for k,v in pins.items()),'actual exact pinned source inventory')
 req(file_sha(PERF/'P10/stream_fields.py')=='62048acb9f25f95e90e6928d3687d455ed63362685ee159dacd1fec7043517e9'and file_sha(PERF/'P11/audit_v14_stock.py')=='3d2b97ddbe1759342955c4451115281dd03372257e379ae9e801f16e5565c2a9','exact frozen independent streaming/score helpers')
 probe=start['probe'];req(len(probe)==4 and len({tuple(r['group'])for r in probe})==4,'actual four independent source groups')
 bpe=ASCII_BPE(vocab)
 for r in probe:req(r['split']=='train'and r['source_split']in ('fit','cal')and sha(r['prompt'].encode())==r['raw_sha']and bpe.encode(r['prompt'].encode())==r['prompt_ids']and len(r['response_ids'])==1 and r['response_ids'][0]not in r['prompt_ids'],'actual exact source/BPE no target in source')
 by={r['key']:r for r in probe};diag=[r for r in rows if r['stage']=='post_training_raw_diagnostic'];req([r['arm']for r in diag]==list(ARMS[:len(diag)]),'actual ordered post-training diagnostic arms')
 out={};allow=[allowed_path(i)for i in range(4)];base=None;base_ix=None
 for z in diag:
  arm=z['arm'];post=z['owner'];h=histo=historical(z['historical_cache']);t=training(rows,arm,probe,start['owner'],z);m=z['raw_training_parity'];seq=call_sequence(z['training_cache_calls']);ix=z['fields'];f={};targets=[]
  birth=z['training_cache_calls'][-1];req(birth['after']['cache_raw_sha']==histo['raw_cache_sha'] and birth['after']['cache_payload']==histo['semantic'] and birth['after']['historical_memory_stamp']==histo['historical_stamp'],'actual historical cache birth retained from last observed training call')
  birth_state=dict(raw_cache_sha=birth['after']['cache_raw_sha'],dependency_content_sha=birth['dependencies']['content_sha'],dependency_content_at_birth=birth['dependencies']['dependencies'],current_dependency_content_sha=histo['live_dependencies']['content_sha'],content_changed_after_birth=birth['dependencies']['content_sha']!=histo['live_dependencies']['content_sha'],birth_payload=birth['returned_payload'],live_historical_admission=histo['live_proof']['flags'])
  if base is None:
   base=z;base_ix=ix
   for _ in field_scan(folder/ix['file'],ix,f,allow,targets):pass
   diff=None;req(z['raw_field_diff'] is None and z['classified']==dict(rows=[],only_reviewed_apical_stamp_slots=True,count=0,raw_parity_waived=False),'actual bare_A reference only')
  else:
   bf={};bt=[];diff=diff_verify(field_scan(folder/base_ix['file'],base_ix,bf,allow,bt),field_scan(folder/ix['file'],ix,f,allow,targets),allow,z['raw_field_diff'])
   req(bf==out['bare_A']['fields']and bt==out['bare_A']['target_fields'],'exact repeated base streamed fingerprints')
   req(classify(z['raw_field_diff'])==z['classified'],'independent classification exact, no expanded raw normalization')
   req([q['shared']for q in t['positions']]==[q['shared']for q in out['bare_A']['teaching']['positions']]and [q['actual_credit']for q in t['positions']]==[q['actual_credit']for q in out['bare_A']['teaching']['positions']],'actual same shared native teacher receipts')
  req(f['raw_owner']==post['owner']==m['raw_owner'],'actual full raw post-training owner fingerprint')
  # Validate exact reviewed four timestamp values against complete streamed owner leaves.
  for i,q in enumerate(m['timestamps']):
   k=allowed_path(i);req(q['path']==['core','language_memory_records',i,'observed_at']and q['pair_id']==t['credits'][i]['pair_id']and q['value']==f['timestamps'][k]['value'],'actual exact allowed UTC observed_at leaf and pair witness')
   dt=datetime.datetime.fromisoformat(q['value']);req(dt.tzinfo is not None and dt.utcoffset()==datetime.timedelta(0),'actual UTC timestamp')
  deps=validate_dep_leaves(targets,histo)
  cls=z['classified'];aa=base['raw_training_parity'];noncache=all(m[k]==aa[k]for k in ('W','ticks','native','pair_credit','raw_rng','raw_organism_rng','normalized_provenance')) and cls['only_reviewed_apical_stamp_slots']
  basehist=base['historical_cache'];payload_eq=histo['semantic']==basehist['semantic'];dep_eq=histo['live_dependencies']['dependencies']==basehist['live_dependencies']['dependencies'] and histo['live_dependencies']['threshold']==basehist['live_dependencies']['threshold'];train_eq=seq['signature']==call_sequence(base['training_cache_calls'])['signature'];strict=m['normalized_owner']==aa['normalized_owner']
  req((noncache,payload_eq,dep_eq,train_eq,strict)==tuple(z[k]for k in ('noncache_non_timestamp_exact','historical_payload_exact','current_dependency_content_exact','training_cache_semantic_exact','raw_strict_parity')),'actual native diagnostic scoped gates independently recomputed without waiver')
  dprobes=[r for r in rows if r.get('arm')==arm and r['stage']=='direct_cache_probe'];direct={}
  for r in dprobes:req(r['mode'] not in direct,'unique direct cache mode');direct[r['mode']]=direct_probe(r,post,histo)
  panels={}
  for r in rows:
   if r.get('arm')!=arm or r['stage']!='panel':continue
   source=r['panel']['source'];mode=r['mode'];req(source in by and mode not in panels.get(source,{}),'actual one free panel per source/cache mode');panels.setdefault(source,{})[mode]=free_panel(r,by[source],post,histo,bpe)
  term=next((r for r in rows if r.get('arm')==arm and r['stage']=='arm_terminal'),None);result=None
  if term:
   req(set(direct)=={'historical_restored','explicit_cold'} and set(panels)==set(by) and all(set(x)=={'historical_restored','explicit_cold'}for x in panels.values())and term['raw_post_owner_preserved'],'actual completed arm with exact raw post rollback')
   p0,p1=(direct[k]for k in ('historical_restored','explicit_cold'));direct_eq=p0['sequence']['signature']==p1['sequence']['signature']and p0['recomputed_payload']==p1['recomputed_payload']
   ptuple={k:dict(historical=x['historical_restored']['raw_native_signature'],cold=x['explicit_cold']['raw_native_signature'],historical_cache=x['historical_restored']['cache']['signature'],cold_cache=x['explicit_cold']['cache']['signature'],same_actual_physical_full_vocab=x['historical_restored']['raw_native_signature']==x['explicit_cold']['raw_native_signature'],same_cache_semantics=x['historical_restored']['cache']['signature']==x['explicit_cold']['cache']['signature'])for k,x in panels.items()}
   direct_cross=True if arm==ARMS[0]else all(direct[k]['sequence']['signature']==out[ARMS[0]]['direct'][k]['sequence']['signature']for k in direct)
   actual_cross=True if arm==ARMS[0]else ptuple==out[ARMS[0]]['result']['panels']
   result=dict(noncache_non_timestamp_exact=noncache,historical_payload_exact=payload_eq,current_dependency_content_exact=dep_eq,training_cache_semantic_exact=train_eq,same_recompute_hit_and_payload_direct=direct_eq,direct_across_arms=direct_cross,actual_full_vocab_physical_pairs_exact=all(x['same_actual_physical_full_vocab']for x in ptuple.values()),actual_cache_semantics_pairs_exact=all(x['same_cache_semantics']for x in ptuple.values()),actual_across_arms_exact=actual_cross,raw_strict_parity=strict,raw_owner=post['owner'],normalized_owner=m['normalized_owner'],cache_leaf_count=cls['count'],panels=ptuple)
   req(result==term['outcome'],'actual complete arm outcome independent equality')
  out[arm]=dict(owner=post,fields=f,target_fields=targets,verified_dependency_leaves=deps,field_diff=diff,classification=cls,historical=histo,cache_birth=birth_state,raw_training_parity=m,teaching=t,training_cache=seq,direct=direct,panels=panels,result=result)
 term=next((r for r in rows if r['stage']=='terminal'),None)
 if term:
  req(term['phase_witness_started']is False and term['active_credit']is False and term['release_permitted']is False,'no phase admission or active credit')
  if term['status']!='FAIL':
   req(list(out)==list(ARMS) and all(x['result']is not None for x in out.values())and term['actual_owner_restored']and term['raw_strict_parity_waived']is False and term['prior_V12b_V12c_raw_fail_preserved']is True,'actual complete scoped diagnostic and historical failure preserved')
   outcomes={k:x['result']for k,x in out.items()};req(outcomes==term['outcomes'],'actual terminal arm outcomes')
   gates=('noncache_non_timestamp_exact','historical_payload_exact','current_dependency_content_exact','training_cache_semantic_exact','same_recompute_hit_and_payload_direct','direct_across_arms','actual_full_vocab_physical_pairs_exact','actual_cache_semantics_pairs_exact','actual_across_arms_exact')
   ok=all(all(z[g]for g in gates)for z in outcomes.values());req(list(gates)==term['gates']and term['diagnostic_portability_only']==ok and (term['status']=='SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_PASS')==ok,'independent scoped terminal gate')
 req(not any(r['stage'] in ('v12_same_owner_pair','calibration_gate')for r in rows),'no phase witness or calibration')
 prior=None
 if prior_v12c is not None:
  old,op=prefix_read(prior_v12c);req(op['sha256']=='09e96e73fde9f79432cd9d3e2b044fd48f00906354070b4f0e135cc213fc8f58'and old[-1]['status']=='FAIL_STRICT_PARITY','preserved actual prior V12c strict refusal')
  req(old[0]['owner']==start['owner']['owner']and old[0]['W']==start['owner']['W']and old[0]['tick']==start['owner']['tick']and old[0]['probe']==probe,'actual same history initial owner/W/source probe')
  x=[r['receipt']for r in old if r['stage']=='writer'and r.get('arm')=='passive_original_no_reencode'];y=[r['receipt']for r in rows if r['stage']=='writer'and r.get('arm')=='passive_original_no_reencode'];prior=dict(prefix=op,prior_status=old[-1]['status'],same_initial_owner_and_probe=True,actual_passive_writer_receipts_compared=len(y),actual_entire_writer_receipts_equal=sum(a==b for a,b in zip(x,y)))
 return dict(scope='Actual scoped raw cache portability diagnosis only. Native raw owner parity remains separate strict result, no normalization outside reviewed timestamps, no phase or release.',prefix=prefix,source_pin_sha=sha(PIN.read_bytes()),initial_owner=start['owner'],arms=out,terminal=term,prior_v12c=prior)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('fields',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior-v12c',type=Path);a=p.parse_args();d=run(a.raw,a.fields,a.vocab,a.prior_v12c);a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(d['prefix'],[(k,v['result'] is not None)for k,v in d.get('arms',{}).items()],d['terminal']['status']if d['terminal']else'PARTIAL')
