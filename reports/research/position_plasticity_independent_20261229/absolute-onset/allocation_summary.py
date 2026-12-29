"""Compare native allocation runs against stock same-wave observed results."""
import argparse,json,math,hashlib
from pathlib import Path
from summary import validate_score,pair,G,Q,P,EOS
def metrics(d,wave):
 s=next(x for x in d['snapshots'] if x['wave']==wave);qs=s['queries'];assert len(qs)==12
 for q in qs:
  for z in q['rows']:validate_score(z)
 out=dict(wave=wave,short=0,long=0,all_complete=0,first_correct=0,teacher_first_correct=0,eventful=0,teacher_pairs=[],free_pairs=[])
 for j in range(3):
  for teacher in (False,True):
   q=[next(q for q in qs if q['i']==i and q['history_index']==j and q['teacher']==teacher) for i in (0,1)]
   z=pair(q[0]['rows'][0],q[1]['rows'][0]);z.update(history_index=j,complete=[x['complete'] for x in q],decisions=[x['decisions'] for x in q])
   if teacher:
    out['teacher_pairs'].append(z);out['teacher_first_correct']+=sum(r['fresh'] and r['argmax']==r['target'] for r in [x['rows'][0] for x in q])
   else:
    out['free_pairs'].append(z);out['short']+=q[0]['complete'];out['long']+=q[1]['complete'];out['all_complete']+=sum(x['complete'] for x in q);out['eventful']+=sum(z['fresh']);out['first_correct']+=sum(r['fresh'] and r['argmax']==r['target'] for r in [x['rows'][0] for x in q])
 return out
def doses(d,mode):
 rs=d['trace'];r=[z for z in rs if z['status']=='scored'] if mode=='stock' else rs
 k={}
 for t in (G,Q,P,EOS):
  for p in ('onset','continuation','eos'):
   x=[z for z in r if z['target']==t and ('eos' if t==EOS else 'onset' if z['pos']==0 else 'continuation')==p]
   if not x:continue
   k[f'{t}:{p}']=dict(count=len(x),norm=sum(z['actual_w_norm'] if mode=='stock' else z['actual_update_norm'] for z in x),factor=None if mode=='stock' else sorted(set(z['factor'] for z in x)),gain=None if mode=='stock' else sum(z['gain'] for z in x))
 if mode!='stock':
  assert all(abs(v-1)<1e-10 for v in d['nominal_budget'].values())
  chance=.75 if mode=='onset' else .25
  for z in r:
   if z['target']==G:assert abs(z['factor']-(chance if z['pos']==0 else 1-chance))<1e-12
   elif z['target']==P:assert z['factor']==.5
   else:assert z['factor']==1.
 return k
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
 result=[]
 for seed in (302,304):
  allr=[]
  for mode in ('stock','onset','reverse'):
   f=a.dir/f"{seed}_{'trace' if mode=='stock' else mode}.json";d=json.loads(f.read_text());assert d['seed']==seed and d['rollback_verified']
   q=dict(seed=seed,mode=mode,physical_ticks=d['physical_ticks'],SLL=d['scored'],extra_probe_ticks=d['extra_probe_ticks'],metrics=[metrics(d,w) for w in (2,12)],doses=doses(d,mode),receipt_sha256=hashlib.sha256(f.read_bytes()).hexdigest());result.append(q);allr.append(d)
  assert allr[1]['initial']==allr[2]['initial'] and allr[1]['rng']==allr[2]['rng']
 (a.dir/'allocation_summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for q in result:
  print(q['seed'],q['mode'],q['physical_ticks'],q['SLL'],[(r['wave'],r['short'],r['long'],r['first_correct'],r['eventful'],[p['full_margin'] for p in r['free_pairs']]) for r in q['metrics']]);print('dose garden',q['doses'].get(f'{G}:onset'),q['doses'].get(f'{G}:continuation'))
