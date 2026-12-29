import json,sys
from pathlib import Path
w=Path(sys.argv[1])
r={m:list(map(json.loads,(w/f'{m}-main.jsonl').open())) for m in ['stock','candidate']}
for m,n in r.items():
 assert n[-1]['status']=='complete' and 'exit 0' in (w/f'{m}-guard.log').read_text()
 assert n[0]['runtime']==n[-1]['runtime'] and len([x for x in n if x['stage']=='state_restore' and x['exact']])==2
 assert len([x for x in n if x['stage']=='free'])==20
assert r['stock'][0]['owner']==r['candidate'][0]['owner'] and r['stock'][0]['cases']==r['candidate'][0]['cases']
assert r['stock'][0]['checkout']=='d8bce5d6c5147b59b21cd331584a1efc85435c44' and r['candidate'][0]['checkout']=='4b723f59795bcf71ffe4aaf639184795e1d0e712'
assert r['stock'][0]['runtime']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
assert r['candidate'][0]['runtime']=='8a8eb0a7b55bd7f84a52ca9facb0e5d943cda59a59d6a2f7bf57a4f4bdf564c8'
a,b=[n[1] for n in r.values()]
assert a['stage']==b['stage']=='explicit_conflict' and a['exact_owner'] and b['exact_owner']
assert a['entered_imprint'] and a['returned'] and b['error']=='conflicting explicit roles for one observed filler span' and not b['entered_imprint'] and not b['returned']
t={m:[x for x in n if x['stage']=='train'] for m,n in r.items()}
assert len(t['stock'])==len(t['candidate'])==3 and all(a['schedule']==b['schedule'] for a,b in zip(*t.values()))
def events(z,kind):return [e for e in z['events'] if e['kind']==kind]
def row(z):
 rw=events(z,'rewrite');p=events(z,'prepare');f=events(z,'first_component')
 assert len(rw)==len(p)==len(f)==1
 rw,p,f=rw[0],p[0],f[0];rr=z['row']
 return {'case':z['case'],'phase':z['phase'],'binding':rw['bindings'],'canonical':rw['canonical'],'raw':p['raw']['sha'],'chosen':p['chosen']['sha'],'poles':[x['sha'] for x in p['poles']],'indices':p['indices'],'query':f['query']['sha'],'presented':f['presented']['sha'],'feature':f['feature']['sha'],'eventful':f['eventful'],'winner':rr['decision_ids'][0] if rr['decision_ids'] else None,'exact':rr['exact_eos'],'first_correct':rr['first_correct'],'immediate_eos':rr['immediate_eos'],'raw_row':rr}
records={m:{(x['phase'],x['case']):row(x) for x in n if x['stage']=='free'} for m,n in r.items()}
assert records['stock'].keys()==records['candidate'].keys()
out={'source_gate':{m:(w/f'{m}-current-qualification.log').read_text().splitlines()[-1] for m in r},'conflict':{m:{k:n[1][k] for k in ('error','entered_imprint','returned','exact_owner')} for m,n in r.items()},'whole_owner_training_exact':all(all(a[k]==b[k] for k in ('ticks','credits','before','after','updates')) for a,b in zip(*t.values())), 'training_W_bank_clock_credit_exact':all(all(a[k]==b[k] for k in ('ticks','credits','schedule','updates')) and all(a[x][k]==b[x][k] for x in ('before','after') for k in ('W','bank','clock','binder')) for a,b in zip(*t.values())),'arms':{},'case_cross':[]}
for m,n in r.items():
 z=records[m]; train=[v for (p,k),v in z.items() if p=='after_training' and k.startswith('train-')]
 rows=[x for x in n if x['stage']=='free']
 out['arms'][m]={'train_exact':sum(x['exact'] for x in train),'train_n':len(train),'free':len(rows),'eval_ticks':sum(x['row']['physical_ticks'] for x in rows),'train_ticks':sum(x['ticks'] for x in t[m]),'updates':sum(x['updates'] for x in t[m]),'probes':{'-'.join(k):{a:b for a,b in v.items() if a!='raw_row'} for k,v in z.items()}}
for k,s in records['stock'].items():
 c=records['candidate'][k];same={name:s[name]==c[name] for name in ('binding','canonical','raw','chosen','poles','indices','query','presented','feature','eventful','winner','exact','raw_row')}
 out['case_cross'].append({'phase':k[0],'case':k[1],'same':same})
for phase in ('initial','after_training'):
 for arm,z in records.items():
  values=[z[phase,k] for k in ('implicit','explicit-directory','explicit-archive','explicit-absent','multi-implicit','multi-explicit')]
  controls={}
  for k in ('explicit-directory','explicit-absent','explicit-archive'):
   a,b=z[phase,'implicit'],z[phase,k]
   controls[k]={f:a[f]==b[f] for f in ('raw','chosen','poles','query','presented','feature','winner')}
  controls['multi-explicit']={f:z[phase,'multi-implicit'][f]==z[phase,'multi-explicit'][f] for f in ('raw','chosen','poles','query','presented','feature','winner')}
  out['arms'][arm][phase+'_within_owner']=controls
# The scope gate for promotion is intentionally strict, even when route changes are real.
out['strict_train_gate_passed']=all(v['train_exact']==4 for v in out['arms'].values())
print(json.dumps(out,indent=2,allow_nan=False))
