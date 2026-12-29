import json,sys,collections,gzip
from pathlib import Path
w=Path(sys.argv[1]);out={}
for tag in sys.argv[2:] or ['2391-neutral']:
 n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));guard=(w/f'{tag}-guard.log').read_text();assert n[-1]['status']=='complete' and 'exit 0'in guard
 gate=next(z for z in n if z['stage']=='historical_gate');assert all(gate[k]for k in ('W_exact','bank_exact','clock_exact'))
 hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-relational-source-pointer'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 for phase in ('initial','after_training'):
  q=[z for z in n if z['stage']=='free'and z['label']==phase];h=[z for z in hist if z['stage']=='free'and z['label']==phase];assert len(q)==len(h)==16 and all(z['case']==v['case']and z['row']==v['row']for z,v in zip(q,h))
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 for z in tr)
 trainkeys={z['key']for z in n[0]['cases'] if z['split']=='train'};fr=[z for z in n if z['stage']=='train_free_read'];t=[z for z in n if z['stage']=='teacher_stop'];assert len(fr)==len(t)==4 and {z['case']for z in fr}=={z['case']for z in t}==trainkeys and all(z['exact_owner']for z in t)
 g=next(z for z in n if z['stage']=='fit_gate');modes=[z['mode']for z in n if z['stage']=='fit'];rest=[z for z in n if z['stage']=='W_restore'];assert [z['mode']for z in rest]==modes and all(z['exact']for z in rest)
 if g['qualified']:
  assert all(z['eventful']and z['dot_error']<1e-5 for z in fr)and all(len(z['rows'])==1 and z['rows'][0]['eventful']and z['rows'][0]['dot_error']<1e-5 for z in t)
  assert modes==(['capacity_margin','norm_sham']if g['margin_gate']['bounded']['qualified']else [])
  if modes:
   fs={z['mode']:z for z in n if z['stage']=='fit'};assert max(abs(x-y)for x,y in zip(fs[modes[0]]['actual_norms'],fs[modes[1]]['actual_norms']))<1e-5 and min(fs['capacity_margin']['actual_continue_margins'])>=.10-1e-5 and g['EOS_frozen'] and all(z['EOS_unchanged'] and z['actual_norms'][-1]==0 for z in fs.values())
   if g['preserve_exact_STOP']:assert fs['capacity_margin']['actual_STOP_score_delta_max']<1e-5
   else:assert min(fs['capacity_margin']['actual_STOP_margins'])>=.10-1e-5
   for mode in modes:
    post=[z for z in n if z['stage']=='teacher_stop_after'and z['mode']==mode];assert len(post)==4 and all(z['exact_owner']and len(z['rows'])==1 and z['rows'][0]['dot_error']<1e-5 for z in post)
 rr=[z for z in n if z['stage']=='free'];assert len(rr)==32+16*len(modes) and sum(z['stage']=='state_restore'and z['exact']for z in n)==2+len(modes)
 base={z['case']:z for z in rr if z['label']=='after_training'};panels={}
 for label in ('initial','after_training',*('fit_'+m for m in modes)):
  q=[z for z in rr if z['label']==label];assert len(q)==16;groups=collections.defaultdict(list)
  for z in q:
   r=z['row'];groups[r['pair']].append(r);assert r['full_rank'][0]['full_vocabulary_count']==50257
  panels[label]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'immediate_EOS':sum(z['row']['immediate_eos']for z in q),'heldout_immediate_EOS':sum(z['row']['immediate_eos'] and z['row']['split']=='heldout' for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'both':sum(len(v)==2 and all(r['exact_eos']for r in v)for v in groups.values()),'heldout_both':sum(len(v)==2 and v[0]['split']=='heldout'and all(r['exact_eos']for r in v)for v in groups.values()),'first_feature_same_as_baseline':sum(z['row']['full_rank'][0]['feature_sha256']==base[z['case']]['row']['full_rank'][0]['feature_sha256']for z in q)}
 out[tag]={'free':len(rr),'eval_ticks':sum(z['row']['physical_ticks']for z in rr)+sum(z['physical_ticks']for z in t)+sum(z['physical_ticks']for z in n if z['stage']=='teacher_stop_after'),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(c['updated']for z in tr for c in z['credits']),'historical':gate|{'initial_raw_exact':16,'final_raw_exact':16},'fit_gate':g,'fit':[z for z in n if z['stage']=='fit'],'teacher_stop_after':[z for z in n if z['stage']=='teacher_stop_after'],'panels':panels,'guard':guard}
print(json.dumps(out,indent=2))
