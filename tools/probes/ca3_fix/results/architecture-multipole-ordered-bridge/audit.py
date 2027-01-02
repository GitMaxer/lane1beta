"""Actual native ordered-vs-sorted multipole bridge audit."""
import sys,json,gzip
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from statistics import median
w=Path(sys.argv[1]);p=Path(__file__).parent.parent
hist=list(map(json.loads,gzip.open(p/'architecture-role-code-counterbalance-independent/results/original-main.jsonl.gz','rt')))
cases={x['key']:x for x in hist[0]['cases']}
def scan(r,which):
 assert r[-1]['status']=='complete'
 assert all(r[0][k]==hist[0][k] for k in ('runtime','torch','seed','mapping','cases','owner'))
 assert len([z for z in r if z['stage']=='state_restore' and z['exact']])==2
 train=[z for z in r if z['stage']=='train'];oldtrain=[z for z in hist if z['stage']=='train']
 assert len(train)==3 and all(a['schedule']==b['schedule'] for a,b in zip(train,oldtrain))
 free={(z['label'],z['case']):z for z in r if z['stage']=='free'}
 assert len(free)==32
 F={x['case']:x for x in r if x['stage']=='phase_first_read'};S={x['case']:x for x in r if x['stage']=='phase_teacher_stop'}
 assert F.keys()==S.keys()==cases.keys() and all(v['exact_owner'] and len(v['rows'])==1 for v in S.values())
 assert all(z['cue']['actual_presented_input_exact'] for z in F.values()) and all(z['rows'][0]['cue']['actual_presented_input_exact'] for z in S.values())
 multi=Counter()
 def check(z,label):
  if which=='stock':return
  prep=z['preps'];mods=[v for v in z['mods'] if v.get('path')=='multipole_bridge']
  expected=[v for v in prep if len(v['poles'])>1]
  assert len(expected)==len(mods)
  for a,b in zip(expected,mods):
   assert a['poles']==b['actual_poles'] and len(b['original_poles'])==len(b['actual_poles']) and all(abs(x-1/1.25**.5)<1e-5 for x in b['angle_cos'])
   assert b['sensory_ids']==(b['source_ids'] if which=='ordered' else sorted(b['source_ids']))
  multi[label]+=len(mods)
 for z in train:check(z,'train')
 for (phase,_),z in free.items():check(z,phase)
 groups=defaultdict(list)
 for k,x in cases.items():groups[x['pair']].append(k)
 rows=[]
 for group,ks in groups.items():
  assert len(ks)==2 and len({cases[k]['target'] for k in ks})==2
  a,b=ks;rows.append({'pair':group,'split':cases[a]['split'],'cases':ks,'target_ids':[cases[k]['target'] for k in ks],'winners':[F[k]['winner'] for k in ks],'exact_both':all(free['after_training',k]['row']['exact_eos'] for k in ks),'both_eventful':all(F[k]['eventful'] for k in ks),'query_equal':F[a]['cue']['components']['q_vec']['sha']==F[b]['cue']['components']['q_vec']['sha'],'presented_equal':F[a]['cue']['transmitted']['sha']==F[b]['cue']['transmitted']['sha'],'feature_equal':F[a]['feature_sha']==F[b]['feature_sha'],'pole_counts':[len(free['after_training',k]['preps'][0]['poles']) for k in ks],'multi_bridge':[any(z.get('path')=='multipole_bridge' for z in free['after_training',k]['mods']) for k in ks],'teacher_stop_correct':[S[k]['rows'][0]['eventful'] and S[k]['rows'][0]['winner']==50256 for k in ks]})
 def panel(split):
  keys=[k for k,x in cases.items() if split=='all' or x['split']==split];rs=[z for z in rows if split=='all' or z['split']==split]
  return {'exact':sum(free['after_training',k]['row']['exact_eos'] for k in keys),'n':len(keys),'paired':sum(z['exact_both'] for z in rs),'pairs':len(rs),'available':sum(F[k]['eventful'] for k in keys),'winners':dict(Counter(str(F[k]['winner']) for k in keys)),'immediate_eos':sum(free['after_training',k]['row']['immediate_eos'] for k in keys),'teacher_stop':sum(S[k]['rows'][0]['eventful'] and S[k]['rows'][0]['winner']==50256 for k in keys)}
 return {'free':len(free),'eval_ticks':sum(z['row']['physical_ticks'] for z in free.values())+sum(z['physical_ticks'] for z in S.values()),'train_ticks':sum(z['ticks'] for z in train),'updates':sum(z['updates'] for z in train),'multi_bridge':dict(multi),'train':panel('train'),'heldout':panel('heldout'),'all':panel('all'),'pairs':rows,'owner_terminal':r[-1]['owner']}
out={'stock_historical':scan(hist,'stock')}
for m in ('ordered','sorted'):
 r=list(map(json.loads,(w/f'{m}-main.jsonl').open()))
 assert 'exit 0' in (w/f'{m}-guard.log').read_text()
 out[m]=scan(r,m)
print(json.dumps(out,indent=2,allow_nan=False))
