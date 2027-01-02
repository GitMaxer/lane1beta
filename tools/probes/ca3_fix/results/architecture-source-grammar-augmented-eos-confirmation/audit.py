import json,sys,collections
from pathlib import Path
w=Path(sys.argv[1]);out={}
for s in tuple(map(int,sys.argv[2:])) or (2333,2339):
 tag=f'{s}-typed';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));assert n[-1]['status']=='complete'
 hist=next(z for z in n if z['stage']=='historical_owner_comparison');assert hist['raw_exact']==16 and all(hist[k]for k in ('W_exact','bank_exact','clock_exact'))
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==3
 aug=next(z for z in n if z['stage']=='source_augmentation');assert {x['prompt']for x in n[0]['cases']}.isdisjoint({x['prompt']for x in aug['cases']})
 trainkeys={z['key']for z in n[0]['cases']if z['split']=='train'}|{z['key']for z in aug['cases']}
 tf=[z for z in n if z['stage']=='teacher'];fr=[z for z in n if z['stage']=='free_train_read'];assert len(tf)==len(fr)==8 and {z['case']for z in tf}=={z['case']for z in fr}==trainkeys and all(z['exact_owner']for z in tf)
 gate=next(z for z in n if z['stage']=='fit_gate');modes=[z['mode']for z in n if z['stage']=='fit'];rest=[z for z in n if z['stage']=='W_restore'];assert [z['mode']for z in rest]==modes and all(z['exact']for z in rest)
 if gate['qualified']:
  assert all(z['actual']['eventful']and z['actual']['max_dot_error']<1e-5 for z in fr)and all(len(t['rows'])==2 and all(r['eventful']and r['max_dot_error']<1e-5 for r in t['rows'])for t in tf)
  assert modes==[k for k in ('base_eos','augmented_eos')if gate['variants'][k]['qualified']]+(['eos_norm_sham']if gate['variants']['augmented_eos']['qualified']else [])
  if gate['variants']['augmented_eos']['qualified']:
   fs={z['mode']:z for z in n if z['stage']=='fit'};assert max(abs(a-b)for a,b in zip(fs['augmented_eos']['column_delta_norm'],fs['eos_norm_sham']['column_delta_norm']))<1e-5
 rr=[z for z in n if z['stage']=='free'];assert len(rr)==36+20*len(modes) and sum(z['stage']=='state_restore'and z['exact']for z in n)==3+2*len(modes)
 panels={}
 for label in ('initial','after_training','extra_before')+tuple(v for k in modes for v in ('fit_'+k,'extra_'+k)):
  q=[z for z in rr if z['label']==label];assert len(q)==(4 if label.startswith('extra')else 16)
  panels[label]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'actual_rank':[{'case':z['case'],'rank':z['row']['full_rank'][0].get('rank'),'eos_winner':z['row']['full_rank'][0].get('winner_is_eos'),'available':z['row']['full_rank'][0]['eventful']}for z in q]}
 out[tag]={'free':len(rr),'eval_ticks':sum(z['row']['physical_ticks']for z in rr)+sum(z['physical_ticks']for z in tf),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'historical':hist,'fit_gate':gate,'fit':[z for z in n if z['stage']=='fit'],'panels':panels,'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
