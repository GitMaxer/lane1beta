import json,sys,collections,gzip
from pathlib import Path
W=Path(__file__).parent;out={}
for s in (2339,):
 tag=f'{s}-typed';n=list(map(json.loads,gzip.open(W/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete';tr=[z for z in n if z['stage']=='train'];assert len(tr)==3
 teacher=[z for z in n if z['stage']=='teacher'];assert len(teacher)==4 and all(z['exact_owner']and len(z['rows'])==2 for z in teacher);gate=next(z for z in n if z['stage']=='fit_gate')
 def stat(rr):
  g=collections.defaultdict(list)
  for z in rr:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
  assert len(rr)==16
  return {'exact':sum(z['row']['exact_eos']for z in rr),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rr),'available':sum(z['row']['full_rank'][0]['eventful']for z in rr),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout' and all(z['row']['exact_eos']for z in v)for v in g.values()),'first_eos':sum(z['row']['full_rank'][0]['eventful']and z['row']['full_rank'][0]['winner_is_eos']for z in rr)}
 rows=[z for z in n if z['stage']=='free'];labels=list(dict.fromkeys(z['label']for z in rows));assert labels==(['initial','after_training','eos_teacher_fit','eos_free_train_fit','eos_norm_sham']if gate['qualified']else ['initial','after_training']);assert all(z['exact']for z in n if z['stage']in ('state_restore','W_restore'))
 hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-source-grammar-type-bind'/f'{s}-typed-results'/f'{s}-typed-main.jsonl.gz','rt')))
 after=[z for z in rows if z['label']=='after_training'];prior=[z for z in hist if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');historical=sum(x['case']==y['case']and all(x['row'][k]==y['row'][k]for k in fields)for x,y in zip(after,prior));assert len(after)==len(prior)==16
 current=next(z['owner']for z in n if z['stage']=='state_restore'and z['label']=='after_training');old=hist[-1]['owner'];history={'raw_equal':historical,'W':current['W']==old['W'],'bank':current['bank']==old['bank'],'clock':current['clock']==old['clock'],'digest_equal':current['digest']==old['digest']}
 trcases={z['key'] for z in n[0]['cases'] if z['split']=='train'};assert {z['case']for z in teacher}==trcases
 free_train=[z['actual']for z in n if z['stage']=='free_train_read'];assert len(free_train)==4 and {z['case']for z in free_train}==trcases
 if gate['qualified']:
  assert all(z['eventful']and z['max_dot_error']<1e-5 for z in free_train)
  assert all(r['eventful']and r['max_dot_error']<1e-5 for t in teacher for r in t['rows']) and sum(z['stage']=='W_restore' for z in n)==3
 base={z['case']:z for z in after};read_comparison={}
 for label in labels[2:]:
  q=[z for z in rows if z['label']==label];g=collections.defaultdict(list)
  for z in q:
   r=z['row']['full_rank'][0];b=base[z['case']]['row']['full_rank'][0]
   g[z['row']['contrast']].append({'case':z['case'],'actual_read_equal_baseline':r.get('feature_sha256')==b.get('feature_sha256'),'baseline_margin':b.get('margin'),'actual_margin':r.get('margin'),'native_exact':z['row']['exact_eos'],'rank':r.get('rank'),'first_eos':r.get('winner_is_eos'),'available':r['eventful']})
  read_comparison[label]=g
 out[tag]={'read_comparison':read_comparison,'historical':history,'free':len(rows),'eval_ticks':sum(z['row']['physical_ticks']for z in rows)+sum(z['physical_ticks']for z in teacher),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'actual_teacher_ticks':sum(z['physical_ticks']for z in teacher),'fit_gate':gate,'fit':[z for z in n if z['stage']=='fit'],'panels':{label:stat([z for z in rows if z['label']==label])for label in labels},'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
