import json,sys,gzip,collections
from pathlib import Path
w=Path(__file__).parent;out={};hist=Path(__file__).parent.parent/'architecture-adaptive-edit-sparse-address'
for s in (2293,):
 tag=f'{s}-raw';n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete'
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and sum(len(z['imprints'])for z in tr)==36
 x=next(z for z in n if z['stage']=='migration');rest=next(z for z in n if z['stage']=='migration_restore');assert rest['exact'] and rest['owner']==x['before'] and x['raw_bank_exact']and x['raw_usage_exact']and x['provenance_imprints']==36
 rr=[z for z in n if z['stage']=='free'];assert len(rr)==48 and sum(z['stage']=='state_restore'and z['exact']for z in n)==3
 panels={l:[z for z in rr if z['label']==l]for l in ('after_training','migrated_family','raw_return')};assert all(len(p)==16 for p in panels.values())
 fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 def exact(a,b):return sum(x['case']==y['case']and all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(a,b))
 history={}
 for arm,label in (('raw','after_training'),('family','migrated_family')):
  h=list(map(json.loads,gzip.open(hist/f'{s}-{arm}-results/{s}-{arm}-main.jsonl.gz','rt')));hrr=[z for z in h if z['stage']=='free'and z['label']=='after_training'];history[arm]={'raw_equal':exact(panels[label],hrr),'W_exact':h[-1]['owner']['W']==x['before']['W'],'bank_exact':h[-1]['owner']['bank']==(x['before']['bank']if arm=='raw'else x['after']['bank'])}
 assert exact(panels['after_training'],panels['raw_return'])==16
 out[tag]={'free':48,'eval_ticks':sum(z['row']['physical_ticks']for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'history':history,'roundtrip':16,'migration':x,'panels':{l:{'available':sum(z['row']['full_rank'][0]['eventful']for z in p),'exact':sum(z['row']['exact_eos']for z in p),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in p)}for l,p in panels.items()},'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
