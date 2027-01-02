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
 teachers=[z for z in n if z['stage']=='teacher_panel'];assert len(teachers)==16 and sum(z['stage']=='teacher_panel_restore'and z['exact']for z in n)==4
 modes={m:{z['case']:z for z in teachers if z['mode']==m}for m in ('stock0','recovery_stock','recovery_high','recovery_uniform')}
 for mode,p in modes.items():
  assert len(p)==4 and set(p)==set(modes['stock0'])
  for k,z in p.items():
   assert z['exact_owner'] and z['content']==modes['stock0'][k]['content'] and z['STOP']['dot_error']<1e-5 and len(z['actions'])<=1
   if mode!='stock0':
    b=modes['recovery_stock'][k];assert bool(z['actions'])==bool(b['actions'])
    if z['actions']:
     a=z['actions'][0];r=b['actions'][0];assert all(a[x]==r[x]for x in ('clock','actual_active','gate_weights','previous_best','ado_before'))
     assert abs(sum(a['dose'])-a['drop'])<1e-6
     first=[t for t in z['neural']if t['clock']==a['clock']];assert set(t['zone']for t in first)==set(a['actual_active']) and all(abs(t['ado']-a['ado_after'][t['zone']])<1e-9 for t in first)
  if mode=='stock0':assert not any(z['actions']for z in p.values())
 for k,z in modes['recovery_high'].items():
  if z['actions']:assert abs(z['actions'][0]['drop']-modes['recovery_uniform'][k]['actions'][0]['drop'])<1e-6
 stats={m:{'eventful':sum(z['STOP']['eventful']for z in p.values()),'EOS_winner':sum(z['STOP']['winner']==50256 for z in p.values()),'triggers':sum(bool(z['actions'])for z in p.values()),'rows':{k:{'STOP':z['STOP'],'actions':z['actions'],'ticks':z['physical_ticks']}for k,z in p.items()}}for m,p in modes.items()}
 fr=[z for z in n if z['stage']=='free'];out[tag]={'free':len(fr),'eval_ticks':sum(z['row']['physical_ticks']for z in fr)+sum(z['physical_ticks']for z in teachers),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'historical':gate|{'initial_raw_exact':16,'final_raw_exact':16},'teacher_panels':stats,'teacher_observations':16,'guard':guard}
print(json.dumps(out,indent=2))
