#!/usr/bin/env python3
"""Independent actual V12c diagnostic audit. Full typed field tree streamed; no native owner."""
from pathlib import Path
import argparse,base64,collections,datetime,hashlib,json,math,sys
import numpy as np
from stream_fields import *
ROOT=Path(__file__).resolve().parents[2]
PIN=Path(__file__).with_name('V12C_SOURCE_PINS_FROZEN.json')
ARMS=('bare_A','bare_B','source_only_old','old_clone_source','passive_original_no_reencode')
MODES={'bare_A':'bare_stock','bare_B':'bare_stock','source_only_old':'bare_with_source_observer','old_clone_source':'stock_observe','passive_original_no_reencode':'stock_passive_original'}
def prefix_read(path):
 h=hashlib.sha256();rows=[];size=path.stat().st_size;consumed=0
 with path.open('rb') as f:
  while consumed<size:
   l=f.readline(size-consumed)
   if not l.endswith(b'\n'):break
   h.update(l);consumed+=len(l);rows.append(json.loads(l))
 return rows,dict(complete_bytes=consumed,complete_lines=len(rows),sha256=h.hexdigest(),initial_size=size,trailing_partial_bytes=size-consumed)
def f32(r,key,n):
 b=base64.b64decode(r[key+'_b64'],validate=True);req(sha(b)==r[key+'_sha'],'actual '+key+' FP32 bytes');x=np.frombuffer(b,dtype='<f4');req(x.shape==(n,)and np.isfinite(x).all(),'actual '+key+' finite shape');return x
def observed_writer(x,source,position,credit,prior,arm):
 rr=f32(x,'teacher_read',516);sc=f32(x,'scores',50257)
 req(x['source']==source['key']and x['source_sha']==source['raw_sha']and x['source_split']==source['source_split']and x['bpe_sha']==sha(canon(source['prompt_ids'])),'actual writer source binding')
 req(sha(canon({k:v for k,v in x.items()if k!='receipt_sha'}))==x['receipt_sha'],'actual writer receipt SHA')
 req(x['teacher_target']==x['target_col']==credit['target_token_id']and x['score_count']==50257 and int(np.argmax(sc))==credit['predicted_before_update']and float(sc[x['target_col']])==x['target_score'] and float(sc.max())==x['top_score']and int((sc>sc[x['target_col']]).sum())+1==x['target_rank'],'actual full score target and native predicted ID')
 expected=1.-float(np.exp(float(sc[x['target_col']])-float(sc.max()))/np.exp(sc.astype(float)-float(sc.max())).sum());req(abs(expected-x['teacher_error'])<2e-6 and digest(x['error_sha']),'actual target error numeric plus exact native error hash receipt')
 req(x['optimizer_supported'] and x['w_before']==prior==x['delta_certificate']['before'] and x['w_after']==x['delta_certificate']['expected_after'] and abs(x['w_applied']-x['actual_delta_norm'])<=2e-6 and abs(x['w_applied']-x['delta_certificate']['rounded_norm'])<=2e-6,'actual stock rounded W chain certificate')
 req(x['raw_gain']>0 and x['raw_dose']>0 and np.linalg.norm(rr)>0,'actual native gain/read dose')
 if arm=='old_clone_source':
  req(x['source_group']==source['group'],'actual old source group')
  w=f32(x,'write_read',516);req(np.array_equal(w,rr)and x['teacher_read_sha']==x['write_read_sha']and x['raw_gain']==x['actual_gain']and x['actual_after']==x['w_after']and x['actual_angle']==0 and x['cap']is None and x['candidate_status']=='passive_exact_stock','old observed clone actual passive W gain/read')
 else:req(x['candidate_status']=='passive_unmodified_native_writer'and x['eventful']and 'write_read_b64'not in x,'new passive original witness, no substitute writer')
 return {k:x[k]for k in ('teacher_read_sha','scores_sha','error_sha','raw_gain','raw_dose','w_before','w_after','delta_certificate','actual_delta_norm','teacher_error','target_rank','target_score','top_score','score_count','receipt_sha','ticks','actual_phase','temporal_applied','mesh_applied')}
def check_timestamps(meta,cr,fields):
 ts=meta['timestamps'];req(len(ts)==4 and len(cr)==4,'exact observed_at timestamp count')
 for i,(r,c) in enumerate(zip(ts,cr)):
  k=allowed_path(i);req(r['path']==['core','language_memory_records',i,'observed_at']and r['pair_id']==c['pair_id']and fields['timestamps'][k]['value']==r['value'],'actual hashed observed_at leaf and pair join')
  t=datetime.datetime.fromisoformat(r['value']);req(t.tzinfo is not None and t.utcoffset()==datetime.timedelta(0),'actual UTC timestamp')
def verify_arm(rows,probe,start,arm,diag):
 wr=[r for r in rows if r.get('arm')==arm and r['stage']=='writer'];cr=[r for r in rows if r.get('arm')==arm and r['stage']=='native_pair_credit'];ts=[r for r in rows if r.get('arm')==arm and r['stage']=='training'];pr=[r for r in rows if r.get('arm')==arm and r['stage']in ('v12_actual_prepare','v12c_actual_prepare')]
 req(len(wr)==8 and len(cr)==4 and len(ts)==1 and len(pr)==(0 if arm in ('bare_A','bare_B')else 4),'actual 4-source complete arm inventory')
 t=ts[0];meta=diag['after'];req(diag['before']==start['owner'] and t['wave']==1 and t['mode']==MODES[arm]and t['lessons']==[r['key']for r in probe]and t['start_tick']==start['tick']==0 and t['physical_ticks']==t['end_tick']==meta['ticks']==40 and t['scored']==t['expected_positions']==8 and t['eventless']==0 and t['native']==meta['native']=={'dendritic':8,'hippocampal':4,'sll':8},'actual same source and native physical training')
 req(t['cloned_writer_sha']=='none'if arm in ('bare_A','bare_B','source_only_old')else (t['cloned_writer_sha']=='no_native_writer_patch'if arm=='passive_original_no_reencode'else digest(t['cloned_writer_sha'])),'actual native writer mode')
 z=[];prior=start['W']
 for i,r in enumerate(probe):
  k=r['key'];lesson=f'wave1-{i}-{k}';targets=r['response_ids']+[50256];credit=cr[i]
  req(credit['lesson_id']==lesson and credit['mode']==MODES[arm]and credit['wave']==1 and len(credit['actual'])==2,'actual native pair credit')
  if pr:
   p=pr[i];req(p['source']==k and p['source_sha']==r['raw_sha']and p['token_ids']==r['prompt_ids']and p['poles'],'actual source prep binding')
   if arm=='passive_original_no_reencode':req(p['stage']=='v12c_actual_prepare'and p['observer_extra_encode_calls']==0 and len(p['pieces_sha'])==len(r['prompt_ids'])and all(digest(x)for x in p['pieces_sha']),'actual frozen BPE witness without observer encode')
   else:req(p['stage']=='v12_actual_prepare'and p['address_authority']is False,'old source wrapper no address authority')
  for j,target in enumerate(targets):
   w=wr[2*i+j];x=w['receipt'];c=credit['actual'][j]
   req(w['lesson_id']==x['lesson_id']==lesson and w['wave']==1 and x['position']==j and x['teacher_target']==target and c['target_token_id']==target and c['target_position']==j and c['prefix_ids']==targets[:j]and c['pair_id']==credit['pair_id']and c['loss_status']==x['loss_status']=='scored'and x['scored']and c['mesh_event_available'],'actual native teacher target/prefix/update join')
   d=dict(source=k,position=j,target=target,shared={f:x[f]for f in ('lesson_id','loss_status','position','scored','teacher_target','w_applied')},actual_credit=c)
   if arm in ('old_clone_source','passive_original_no_reencode'):
    ticks=list(range(i*10+3+j*4,i*10+7+j*4));req(x['ticks']==ticks and x['actual_phase']['position']==j and x['actual_phase']['onset']==(j==0)and len(x['actual_phase']['active'])==4,'actual full window native teacher ticks')
    r0=observed_writer(x,r,j,c,prior,arm);prior=x['w_after'];d['observed']=r0
   z.append(d)
 if arm in ('old_clone_source','passive_original_no_reencode'):req(prior==meta['W'],'actual final W chain')
 req(meta['pair_credit']==[r['actual']for r in cr],'actual post owner native pair credit digest witness')
 return dict(training=t,positions=z,credits=cr,meta=meta)
def run(raw,folder,history=None):
 rows,prefix=prefix_read(raw)
 if not rows:return dict(scope='No actual complete start record yet; no claim.',prefix=prefix,completed=[],terminal=None)
 start=rows[0];req(start['stage']=='start'and start['seed']==3601 and tuple(start['arms'])==ARMS and start['tick']==0,'fixed actual fresh V12c scope')
 pins=json.loads(PIN.read_text());req(start['source_pins']==pins and all(sha((ROOT/k).read_bytes())==v for k,v in pins.items()),'actual frozen 26 source pins')
 probe=start['probe'];req(len(probe)==4 and len({tuple(r['group'])for r in probe})==4,'actual four independent source group probe')
 for r in probe:req(r['split']=='train'and r['source_split']in ('fit','cal')and sha(r['prompt'].encode())==r['raw_sha']and len(r['response_ids'])==1 and r['response_ids'][0]not in r['prompt_ids'],'actual teacher absent source and train only')
 initial_ix=start['pristine_fields'];initial=verify_one(folder/initial_ix['file'],initial_ix)
 req(initial['raw_owner']==start['owner']and initial['raw_sha']==initial_ix['raw_sha'],'actual initial full owner export')
 hist=None
 if history is not None:
  old,oldpref=prefix_read(history);req(old[0]['owner']==start['owner']and old[0]['W']==start['W']and old[0]['tick']==start['tick'],'exact historical V12b start owner/W/tick')
  old_inv={r['key']:r for r in old[0]['rows']};req(all(old_inv[r['key']]==r for r in probe),'actual exact historical source cohort')
  hist=dict(prefix=oldpref,start_owner_match=True,old_clone_writers=[r['receipt']for r in old if r['stage']=='writer'and r.get('arm')=='parity_stock_observe'])
 diagnostics=[r for r in rows if r['stage']=='arm_diagnostic'];req([r['arm']for r in diagnostics]==list(ARMS[:len(diagnostics)]),'completed arm order')
 out={};allow=[allowed_path(i)for i in range(4)];base=None;base_ix=None
 for diag in diagnostics:
  arm=diag['arm'];z=verify_arm(rows,probe,start,arm,diag);ix=diag['fields']
  if base is None:
   base=z;base_ix=ix;f=verify_one(folder/ix['file'],ix,allow);diff=None
   req(diag['strict_parity'] and not diag['mismatches']and diag['field_diff']is None,'bare_A reference only')
  else:
   v=compare_files(folder/base_ix['file'],base_ix,folder/ix['file'],ix,allow,diag['field_diff']);f=v['current'];diff=v['differences']
   req(v['base']==out['bare_A']['fields'],'exact repeat base export verification')
   a=base['meta'];b=z['meta'];keys=set(a)-{'raw_owner','timestamps'};m=sorted(k for k in keys if a[k]!=b[k])
   req(m==diag['mismatches']and diag['strict_parity']==(not m and not diff['non_timestamp_differences']['n']),'independent strict old metadata + leaf parity')
   req([q['shared']for q in z['positions']]==[q['shared']for q in base['positions']] and [q['actual_credit']for q in z['positions']]==[q['actual_credit']for q in base['positions']],'actual bare vs observed teacher credit and W applied shared fields')
  req(f['raw_owner']==z['meta']['raw_owner'],'actual post raw owner fingerprint')
  check_timestamps(z['meta'],z['credits'],f)
  out[arm]=dict(strict_parity=diag['strict_parity'],mismatches=diag['mismatches'],fields=f,field_diff=diff,before_owner=diag['before'],after=z['meta'],positions=z['positions'],training=z['training'])
 if 'old_clone_source'in out and hist is not None:
  old=hist.pop('old_clone_writers')
  new=out['old_clone_source']['positions'];req(len(old)==len(new)==8,'exact historical actual writer count')
  hs=('teacher_read_sha','scores_sha','error_sha','raw_gain','raw_dose','w_before','w_after','delta_certificate','actual_delta_norm','teacher_error','target_rank','target_score','top_score','ticks','actual_phase')
  hist['old_clone_entire_writer_receipts_exact']=sum(a==b for a,b in zip(old,[r['receipt']for r in rows if r['stage']=='writer'and r.get('arm')=='old_clone_source']))
  hist['old_clone_same_fields']=all(all(n['observed'][k]==o[k]for k in hs)for n,o in zip(new,old));hist['historical_actual_full_score_read_hashes_equal']=sum(n['observed']['scores_sha']==o['scores_sha']and n['observed']['teacher_read_sha']==o['teacher_read_sha']for n,o in zip(new,old))
 elif hist is not None:hist.pop('old_clone_writers')
 if 'passive_original_no_reencode'in out:
  a=out['old_clone_source']['positions'];b=out['passive_original_no_reencode']['positions'];hs=('teacher_read_sha','scores_sha','error_sha','raw_gain','raw_dose','w_before','w_after','delta_certificate','actual_delta_norm','teacher_error','target_rank','target_score','top_score','ticks','actual_phase','temporal_applied','mesh_applied')
  observed_parity=dict(fields=list(hs),exact_positions=sum(all(x['observed'][k]==y['observed'][k]for k in hs)for x,y in zip(a,b)),differences=[dict(position=i,fields=[k for k in hs if x['observed'][k]!=y['observed'][k]])for i,(x,y)in enumerate(zip(a,b))if any(x['observed'][k]!=y['observed'][k]for k in hs)])
 else:observed_parity=None
 terminal=next((r for r in rows if r['stage']=='terminal'),None)
 if terminal is not None:
  req(terminal['release_permitted']is False and terminal['phase_witness_started']is False,'no phase witness/release')
  if terminal['status'] in ('PASS_NEW_PASSIVE_STRICT_PARITY','FAIL_STRICT_PARITY'):
   req(len(out)==5 and terminal['actual_owner_restored']and terminal['baseline_repeat']==out['bare_B']['strict_parity']and terminal['new_passive_parity']==out['passive_original_no_reencode']['strict_parity']and terminal['old_clone_parity']==out['old_clone_source']['strict_parity']and terminal['source_only_old_parity']==out['source_only_old']['strict_parity'],'actual terminal comparisons and owner restore')
   for arm,z in out.items():
    t=terminal['outcomes'][arm];req(t['strict_parity']==z['strict_parity']and t['mismatches']==z['mismatches']and t['raw_owner']==z['after']['raw_owner']and t['normalized_owner']==z['after']['normalized_owner']and t['W']==z['after']['W']and t['ticks']==z['after']['ticks']and t['native']==z['after']['native'],'actual terminal per arm witness')
   req((terminal['status']=='PASS_NEW_PASSIVE_STRICT_PARITY')==(out['bare_B']['strict_parity']and out['passive_original_no_reencode']['strict_parity']),'strict parity no exception')
 req(not any(r['stage'] in ('panel','v12_same_owner_pair','calibration_gate')for r in rows),'no teacher/free phase or efficacy')
 return dict(scope='Actual V12c five-arm diagnostic, no phase. Exact exported leaf Merkle and scalar hashes; tensors compared by actual typed digest only. No expanded normalization.',prefix=prefix,source_pins_sha=sha(PIN.read_bytes()),initial=initial,initial_W=start['W'],completed=list(out),arm_details=out,historical=hist,observed_read_writer_parity=observed_parity,terminal=terminal,partial_arm_counts=dict(collections.Counter(r.get('arm')for r in rows if r['stage']=='writer'and r.get('arm')not in out)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('fields',type=Path);p.add_argument('--historical',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.raw,a.fields,a.historical);a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(d['prefix'],d['completed'],d['terminal']['status']if d['terminal']else 'PARTIAL')
