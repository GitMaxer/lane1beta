"""Audit actual Stage120 logs; contrast identity contract adapted from Codex audit.py."""
import sys,json,gzip
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from statistics import median
w=Path(sys.argv[1]);p=Path(__file__).parent.parent
hist=list(map(json.loads,gzip.open(p/'architecture-relational-code-phase-contrast/2391-neutral-results/2391-neutral-main.jsonl.gz','rt')))
def load(m):
 r=list(map(json.loads,(w/f'{m}-main.jsonl').open()))
 assert r[-1]['stage']=='summary' and r[-1]['status']=='complete'
 assert 'exit 0' in (w/f'{m}-guard.log').read_text()
 assert r[0]['runtime']==hist[0]['runtime'] and r[0]['torch']==hist[0]['torch']
 assert all(r[0]['owner'][k]==hist[0]['owner'][k] for k in ('W','bank','clock','digest'))
 assert len([z for z in r if z['stage']=='state_restore' and z['exact']])==2
 cases={z['key']:z for z in r[0]['cases']}
 orig={z['key']:z for z in hist[0]['cases']}
 assert set(cases)==set(orig)
 assert all({x:y for x,y in a.items() if x not in ('target','color')}=={x:y for x,y in orig[k].items() if x not in ('target','color')} for k,a in cases.items())
 assert all((cases[k]['target']==orig[k]['target'])==(m=='original') for k in cases)
 assert sorted(Counter(z['target'] for z in cases.values()).values())==[8,8]
 frees={(z['label'],z['case']):z['row'] for z in r if z['stage']=='free'}
 old={(z['label'],z['case']):z['row'] for z in hist if z['stage']=='free'}
 assert len(frees)==len(old)==32
 rawkeys=('decision_ids','raw_decisions','observed_receipt_sha256','observed_vocab_order_sha256','physical_ticks','finish_reason','eventless_decisions')
 assert all(all(frees['initial',k][f]==old['initial',k][f] for f in rawkeys) for k in cases)
 tr=[z for z in r if z['stage']=='train'];ht=[z for z in hist if z['stage']=='train']
 assert len(tr)==3 and all(a['schedule']==b['schedule'] for a,b in zip(tr,ht))
 if m=='original':
  assert frees==old
  assert all(all(a[k]==b[k] for k in ('W','bank','clock')) for a,b in [(r[-1]['owner'],hist[-1]['owner'])])
  assert all(all(a[k]==b[k] for k in ('schedule','ticks','credits')) and all(a['after'][k]==b['after'][k] for k in ('W','bank','clock')) for a,b in zip(tr,ht))
 F={z['case']:z for z in r if z['stage']=='phase_first_read'}
 S={z['case']:z for z in r if z['stage']=='phase_teacher_stop'}
 assert set(F)==set(S)==set(cases) and all(z['exact_owner'] and len(z['rows'])==1 for z in S.values())
 teacher={k:v['rows'][0] for k,v in S.items()}
 for k,z in F.items():
  assert z['cue']['actual_presented_input_exact'] and z['cue']['position']==0 and z['cue']['prefix']==[]
  assert z['feature_sha']==frees['after_training',k]['full_rank'][0]['feature_sha256']
  assert teacher[k]['cue']['actual_presented_input_exact'] and teacher[k]['cue']['prefix']==[cases[k]['target']] and teacher[k]['cue']['position']==1
 if m=='original':
  hF={z['case']:z for z in hist if z['stage']=='phase_first_read'};hS={z['case']:z['rows'][0] for z in hist if z['stage']=='phase_teacher_stop'}
  assert all(F[k]['feature_sha']==hF[k]['feature_sha'] and teacher[k]['feature_sha']==hS[k]['feature_sha'] for k in cases)
 train=[k for k,z in cases.items() if z['split']=='train']; held=[k for k,z in cases.items() if z['split']=='heldout']
 assert len(train)==4 and len(held)==12
 fields=list(F[train[0]]['cue']['components'])+['transmitted','decoder']
 def v(z,field):
  if field=='decoder': x=z['feature']
  elif field=='transmitted':x=z['cue']['transmitted']['vector']
  else:x=z['cue']['components'][field]['vector']
  x=np.array(x);n=np.linalg.norm(x)
  return x/n if n>1e-10 else None
 def similarity(z,y,field):
  a,b=v(z,field),v(y,field)
  return float(a@b) if a is not None and b is not None else None
 def nearest(z,ks,field,ref):
  a=[similarity(z,ref[k],field) for k in ks];a=[b for b in a if b is not None];return max(a) if a else None
 rows=[]
 for k,z in cases.items():
  f=F[k];t=teacher[k];b=frees['after_training',k]
  assert f['dot_error']<1e-5 if f['eventful'] else True
  assert t['dot_error']<1e-5 if t['eventful'] else True
  ids=f['known_ids'];scores=dict(zip(ids,f['known_scores']));alt=next(x for x in ids if x not in (z['target'],50256))
  row={'key':k,'target':z['target'],'winner':f['winner'],'split':z['split'],'family':z['family'],'role':z['role'],'assignment':z['assignment'],'pair':z['pair'],'first':f['eventful'],'exact':b['exact_eos'],'immediate_eos':b['immediate_eos'],'teacher_stop':t['eventful'] and t['winner']==50256,'target_minus_alternate':scores[z['target']]-scores[alt] if f['eventful'] else None,'target_minus_eos':scores[z['target']]-scores[50256] if f['eventful'] else None,'cue':{}}
  for field in fields:
   same=nearest(f,[x for x in train if cases[x]['target']==z['target']],field,F)
   other=nearest(f,[x for x in train if cases[x]['target']!=z['target']],field,F)
   first=nearest(f,train,field,F);stop=nearest(f,train,field,teacher)
   row['cue'][field]={'same':same,'other':other,'first':first,'stop':stop,'own_stop':similarity(f,t,field)}
  rows.append(row)
 def group(ks):
  rs=[z for z in rows if z['key'] in ks];groups=defaultdict(list)
  for z in rs:groups[z['pair']].append(z)
  assert len(groups)*2==len(ks)==len(rs) and all(len(g)==2 and len({x['target'] for x in g})==2 and len({(x['family'],x['split']) for x in g})==1 for g in groups.values())
  same_pairs=[k for k,g in groups.items() if all(z['exact'] for z in g)]
  d={'exact':sum(z['exact'] for z in rs),'n':len(rs),'available':sum(z['first'] for z in rs),'complete_pairs':sorted(same_pairs),'pairs':len(groups),'first_winners':dict(Counter(str(z['winner']) for z in rs)),'per_target':{str(t):{'exact':sum(z['exact'] for z in rs if z['target']==t),'n':sum(z['target']==t for z in rs)} for t in sorted({z['target'] for z in rs})},'teacher_stop':sum(z['teacher_stop'] for z in rs),'immediate_eos':sum(z['immediate_eos'] for z in rs),'median_target_minus_alternate':median(v for z in rs if (v:=z['target_minus_alternate']) is not None),'median_target_minus_eos':median(v for z in rs if (v:=z['target_minus_eos']) is not None)}
  return d
 geom={}
 for f in fields:
  x=[z['cue'][f] for z in rows if z['split']=='heldout']
  valid=[z for z in x if z['same'] is not None and z['other'] is not None]
  phase=[z for z in x if z['first'] is not None and z['stop'] is not None]
  geom[f]={'valid':len(valid),'same_gt_other':sum(z['same']>z['other'] for z in valid),'median_same_minus_other':median(z['same']-z['other'] for z in valid) if valid else None,'phase_valid':len(phase),'stop_gt_first':sum(z['stop']>z['first'] for z in phase)}
 # Two paraphrases share target by construction, both must terminate correctly.
 paraphrase=[]
 for k in held:
  if k.startswith('A-'):
   other='B-'+k[2:];assert other in cases and cases[k]['target']==cases[other]['target'];paraphrase.append([k,other])
 assert len(paraphrase)==4
 return {'train':group(train),'heldout':group(held),'all':group(list(cases)),'matched_heldout_paraphrase_exact':sum(all(frees['after_training',x]['exact_eos'] for x in pair) for pair in paraphrase),'matched_heldout_paraphrase_groups':len(paraphrase),'geometry':geom,'rows':rows,'free':len(frees),'eval_ticks':sum(z['physical_ticks'] for z in frees.values())+sum(z['physical_ticks'] for z in S.values()),'train_ticks':sum(z['ticks'] for z in tr),'updates':sum(z['updates'] for z in tr),'train_targets':dict(Counter(str(q['target']) for x in tr for q in x['credits']))},F
out={};original,F=load('original');reverse,R=load('reversed');out.update(original=original,reversed=reverse)
def cos(a,b):
 x,y=np.array(a),np.array(b);n=np.linalg.norm(x)*np.linalg.norm(y)
 return float(x@y/n) if n>1e-10 else None
compare={}
for field in list(F[next(iter(F))]['cue']['components'])+['transmitted','decoder']:
 def vec(z):
  return z['feature'] if field=='decoder' else (z['cue']['transmitted'] if field=='transmitted' else z['cue']['components'][field])['vector']
 vals=[cos(vec(F[k]),vec(R[k])) for k in F];vals=[v for v in vals if v is not None]
 compare[field]={'valid':len(vals),'median_cosine':median(vals) if vals else None,'identical_vectors':sum(vec(F[k])==vec(R[k]) for k in F)}
out['cross_arm_geometry']=compare
out['cross_arm_heldout']={'same_actual_winner':sum(F[k]['winner']==R[k]['winner'] for k in F if F[k]['split']=='heldout'),'changed_winner':sum(F[k]['winner']!=R[k]['winner'] for k in F if F[k]['split']=='heldout')}
print(json.dumps(out,indent=2,allow_nan=False))
