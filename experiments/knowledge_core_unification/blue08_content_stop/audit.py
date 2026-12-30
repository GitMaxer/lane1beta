"""Audit same-acquired-owner comparative native credit, retaining partial arms."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit_fresh import verify,req
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open()) as f:
  for line in f:
   try:yield json.loads(line)
   except json.JSONDecodeError:break
def one(path):
 raw=list(read(path));s=raw[0];terminal=raw[-1];req(s['stage']=='start' and s['seed']in (3281,3299),'exact fixed cohort')
 source_cases={c['key']:c for c in s['cases']}
 anchor=next((x for x in raw if x['stage']=='same_owner_anchor'),None)
 init=next((x for x in raw if x['stage']=='initial_anchor'),None)
 span=next((x for x in raw if x['stage']=='protection_span'),None)
 baseline=[z for z in raw if z['stage']=='panel' and 'credit_arm' not in z]
 arms={}
 if anchor:
  req(span and len(span['source'])==32 and not span['heldout_fit']and all(k.startswith('train-')for k,p in span['source']),'train-only reference basis')
  req(len([x for x in baseline if x['tag']=='post-A'])==24 and all(x['exact'] for x in baseline if x['tag']=='post-A'),'strict old A24')
  if 'sidecar_records' in anchor:
   records=anchor['sidecar_records'];h=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
   req(h==anchor['sidecar_sha']and len(records)==8,'exact complete acquired source sidecar')
   for rr in records:
    c=source_cases[rr['source_id']];b=bytes.fromhex(rr['q_bytes']);v=np.frombuffer(b,dtype=np.float32)
    req(c['split']=='train' and c['source_role']==rr['role'] and rr['current'] and hashlib.sha256(c['prompt'].encode()).hexdigest()==rr['raw_sha'] and c['prompt'].encode()[rr['start']:rr['end']].decode()==rr['identity'] and hashlib.sha256(b).hexdigest()==rr['q_sha'] and v.shape==(64,)and np.isfinite(v).all()and bool(np.linalg.norm(v)>0),'actual current bounded source-sidecar receipt')

 for arm in s['credit_arms']:
  arm_start=next((x for x in raw if x['stage']=='arm_start'and x['arm']==arm),None)
  if arm_start is None:continue
  rows=[x for x in raw if x.get('credit_arm')==arm];restored=next((x for x in raw if x['stage']=='arm_restored'and x['arm']==arm),None)
  term=next((x for x in rows if x['stage']=='arm_terminal'),None)
  req(anchor and arm_start['owner']==anchor['owner']and arm_start['clock']==960 and arm_start['sidecar']==anchor['sidecar'],'same exact acquired state before arm')
  if restored:req(restored['owner']==anchor['owner'] and restored['clock']==960 and restored['bank']==anchor['bank']and restored['sidecar']==anchor['sidecar'],'same exact acquired restore')
  if not term or not restored:
   arms[arm]=dict(status='PARTIAL',stages=Counter(x['stage']for x in rows),restore=restored);continue
  train=[x for x in rows if x['stage']=='training'];live=[x for x in rows if x['stage']=='live_W'];wr=[x for x in rows if x['stage']=='writer'];writes=[x for x in rows if x['stage']=='scoped_ca3_write'];traces=[x for x in rows if x['stage']=='scoped_native_trace'];credits=[x for x in rows if x['stage']=='native_pair_credit']
  req(len(train)==3 and len(live)==len(wr)==192 and len(writes)==len(traces)==len(credits)==96 and sum(x['physical_ticks']for x in train)==960,'actual B96 complete')
  for x,y in zip(live,wr):
   z=y['receipt'];req(x['lesson_id']==z['lesson_id']and x['position']==z['position'] and x['target']==z['target'] and x['scored']==z['scored'] and x['w_before']==z['w_before'] and x['w_after']==z['w_after'] and abs(x['applied_native_norm']-z['w_applied'])<=1e-6,'actual local writer lineage and applied dose')
   if x['scored']:
    req(x['update_read_norm']<=x['read_norm']*(1+1e-6) and 1<=x['compensation']<=1.5,'bounded actual norm')
    if arm in ('compensated','onset_compensated'):req(x['protected_component_norm']<1e-5,'protected old score direction')
    if arm=='onset_compensated' and x['role']=='STOP':req(x['compensation']==1.,'STOP unscaled control')
    if arm in ('phase_capped','content_capped','content_stop_contrast'):req(x['old_reference_margin_after']>=-2e-5 and x['static_train_reference_count']==32 and x['full_vocabulary']==50257 and not x['heldout_fit'],'actual rounded old train margin reserve')
   if x['scored'] and arm in ('phase_capped','content_capped','content_stop_contrast'):
    h=x['phase_error'];req(h['actual_phase']==x['role'] and h['candidate_error_sha']==x['error_sha'] and abs(h['candidate_norm']-h['native_norm'])<=2e-6*h['native_norm'], 'actual matched phase credit norm')
    if x['role']=='ONSET':req(h['modified'] and h['contrast_ratio']>=1.-2e-6 and x['target']!=50256,'actual onset contrast')
    elif arm=='content_stop_contrast' and x['role']=='STOP':req(h['modified'] and h['stop_contrast'] and h['comparison_token']==x['dose']['content'] and h['contrast_ratio']>=1.-2e-6 and x['target']==50256,'actual STOP vs its witnessed previous teacher token')
    else:req(not h['modified'] and h['original_error_sha']==h['candidate_error_sha'] and h['contrast_ratio']==1.,'exact original STOP/CONTINUE error')
  if arm in ('phase_capped','content_capped','content_stop_contrast'):
   from content_dose import ContentLedger
   reference=json.loads(Path(__file__).with_name('reference_3281.json').read_text())['reference']
   ledger=ContentLedger(reference,arm!='phase_capped')
   for x in live:
    z=ledger.settle(x,x['applied_native_norm'])
    req(x['dose']==z,'independent native per-prefix dose audit')
   dose_summary=ledger.summary()
   rec=next(x for x in rows if x['stage']=='dose_terminal')
   req(all(rec[k]==v for k,v in dose_summary.items()),'actual terminal dose replay')
  else:dose_summary=None
  for w,t,c in zip(writes,traces,credits):
   req(w['row']==t['row'] and w['source']==t['source'] and t['actual_training_target_ids']==source_cases[w['source']]['response_ids']+[50256] and [z['target_token_id']for z in c['actual']]==t['actual_training_target_ids'],'source verified native teacher write')
  panels=[x for x in rows if x['stage']=='panel'];req(Counter(z['tag']for z in panels)=={'final-A':24,'final-B':24,'negative':3},'complete free A/B')
  data=defaultdict(list)
  for z in panels:
   verify(z['events']);want=z['expected'];rr=z['ranks'];first=rr[0];res=z['actual'];req(z['owner_after']==term['final_owner'],'native same-owner evaluation restore')
   for r0,receipt in zip(rr,z['receipts']):
    b=base64.b64decode(r0['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==r0['score_f32_sha256'],'actual full native score')
    if r0['eventful']:req(int(v.argmax())==r0['winner']==receipt['argmax'],'actual native full winner')
   if want:req(z['exact']==(res['decision_ids']==want and res['learned_eos'] and res['eventless_decisions']==0 and res['observed_output'].strip()==source_cases[z['key']]['response']),'native exact+EOS')
   sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row'and x['authority']];aps=[x for x in z['scoped']if x['stage']=='scoped_apical'and x['row']is not None]
   if z['tag']=='negative':req(not sel and not aps,'negative authority')
   cat='first_eventless'if not first['eventful']else 'first_EOS'if first['winner']==50256 and want else 'wrong_first'if want and first['winner']!=want[0]else 'exact'if z['exact']else 'STOP_eventless'if len(rr)>1 and not rr[1]['eventful']else 'STOP_eventful_wrong'
   data[z['tag']].append(dict(key=z['key'],split=z['split'],category=cat,eventful=first['eventful'],exact=z['exact'],authority=len(sel)==1,trace=len(sel)==1 and bool(aps)and all(x['row']==sel[0]['row']and x['trace_status']=='unique'for x in aps),ticks=res['physical_ticks']))
  delta=next(x for x in rows if x['stage']=='actual_terminal_W_delta')
  tf=[x for x in rows if x['stage']=='teacher_prefix'];teacher_fail=[x for x in rows if x['stage']=='teacher_prefix_failure']
  if 'sidecar_records' in anchor:req(len(tf)==8 and not teacher_fail and len({x['key']for x in tf})==8 and all(x['split']=='heldout' and x['owner_after']==term['final_owner'] for x in tf),'complete hardened teacher held-prefix inventory')
  tfcounts=Counter('STOP_eventless'if not x['actual']['termination']['decision_available']else 'STOP_exact'if x['actual']['termination']['correct']else 'STOP_eventful_wrong'for x in tf)
  budgets={}
  for role in ('ONSET','STOP','ALL'):
   q=[x for x in live if x['role']==role or role=='ALL'];sc=[x for x in q if x['scored']]
   budgets[role]=dict(positions=len(q),scored=len(sc),applied=sum(x['applied_native_norm']for x in q),original_potential=sum(x['original_requested_norm']for x in sc),ratio=statistics.median(x['ratio']for x in sc)if sc else None,compensation=statistics.mean(x['compensation']for x in sc)if sc else None)
  sections={tag:{split:dict(n=len(v),exact=sum(x['exact']is True for x in v),eventful=sum(x['eventful']for x in v),authority=sum(x['authority']for x in v),trace=sum(x['trace']for x in v),categories=Counter(x['category']for x in v),cases=v)for split in sorted(set(x['split']for x in xs))if (v:=[x for x in xs if x['split']==split])}for tag,xs in data.items()}
  extra={}
  if arm in ('phase_capped','content_capped','content_stop_contrast'):
   q=[x for x in live if x['scored']]
   extra=dict(mean_alpha=statistics.mean(x['alpha']for x in q),mean_alignment=statistics.mean(x['direction_alignment']for x in q),floor_min=min(x['old_reference_margin_after']for x in q),all_actual_static_margins_preserved=True)
  if arm in ('phase_capped','content_capped','content_stop_contrast'):
   h=[x['phase_error'] for x in live if x['scored'] and x['role']=='ONSET']
   extra.update(phase_onsets=len(h),median_contrast_gain=statistics.median(v['contrast_ratio'] for v in h),min_contrast_gain=min(v['contrast_ratio'] for v in h))
  arms[arm]=dict(status='COMPLETE',terminal=term,restore=restored,delta=delta,budgets=budgets,first_actual_B=next(x for x in live if x['scored']),sections=sections,teacher_prefix=dict(count=len(tf),categories=tfcounts,first_eventful=sum(x['actual']['token_rank_trace'][0]['mesh_event_available']for x in tf),ticks=sum(x['actual']['measured_physical_ticks']for x in tf),failures=teacher_fail),native_train_ticks=sum(x['physical_ticks']for x in train),SLL=sum(x['scored']for x in train),free=len(panels),free_ticks=sum(z['actual']['physical_ticks']for z in panels),static_slack=extra,dose_control=dose_summary)
 return dict(seed=s['seed'],status=terminal.get('status','PARTIAL')if terminal['stage']=='terminal'else 'PARTIAL',anchor=anchor,initial_anchor=init['sha256']if init else None,basis=span,baseline_free=len(baseline),baseline_free_ticks=sum(z['actual']['physical_ticks']for z in baseline),baseline_training_ticks=sum(x['physical_ticks']for x in raw if x['stage']=='training' and 'credit_arm'not in x),baseline_SLL=sum(x['scored']for x in raw if x['stage']=='training' and 'credit_arm'not in x),terminal=terminal if terminal['stage']=='terminal'else None,arms=arms)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={str(i):one(p)for i,p in enumerate(a.paths)}
 a.out.write_text(json.dumps(d,indent=2,allow_nan=False))
 for v in d.values():
  print('seed',v['seed'],v['status'])
  for k,x in v['arms'].items():print(k,x['status'],x.get('terminal'),x.get('budgets',{}).get('ALL'),x.get('delta'),x.get('static_slack'))
if __name__=='__main__':main()
