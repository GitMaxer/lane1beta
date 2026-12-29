"""Audit scalar training and physical inference snapshots; no inference reconstruction."""
import argparse,json,math,hashlib
from pathlib import Path
G,Q,P,EOS=11376,5897,3108,50256
def validate_score(r):
 assert len(r['track'])==len(r['scores'])==4 and r['track']==[G,Q,P,EOS]
 assert len(r['top2'])==2 and all(math.isfinite(x) for x in r['scores'])
 if 'target' in r:
  assert r['rival']!=r['target'] and 1<=r['rank']<=50257
  assert abs(r['target_score']-r['rival_score']-r['margin'])<1e-5
  if r['target'] in r['track']:assert abs(r['target_score']-r['scores'][r['track'].index(r['target'])])<1e-7
  if r['rival'] in r['track']:assert abs(r['rival_score']-r['scores'][r['track'].index(r['rival'])])<1e-7
  assert (r['margin']>=0)==(r['rank']==1)
def pair(a,b):
 assert a['pos']==b['pos']==0 and a['target']==G and b['target']==Q and a['prefix']==b['prefix']==[]
 m0=a['scores'][0]-a['scores'][1];m1=b['scores'][0]-b['scores'][1]
 D=m0-m1;B=(m0+m1)/2;clear=min(m0,-m1);assert abs(clear-(D/2-abs(B)))<1e-9
 return dict(fresh=[a['fresh'],b['fresh']],m_short=m0,m_long=m1,D=D,B=B,clearance=clear,full_margin=[a['margin'],b['margin']],rivals=[a['rival'],b['rival']],ranks=[a['rank'],b['rank']],winner=[a['argmax'],b['argmax']])
def audit(d):
 assert d['final_original_replay'] and d['rollback_verified'] and d['seed'] in (302,304)
 rows=d['trace'];assert len(rows)==12*7 and sum(r['status']=='scored' for r in rows)==d['scored']
 for r in rows:
  validate_score(r['pre']);validate_score(r['post'])
  assert r['pre']['target']==r['post']['target']==r['target']
  if r['status']=='scored':assert r['fresh'] and r['actual_w_norm']>=0
  else:assert r['pre']['logit_sha']==r['post']['logit_sha']
 waves=[]
 for s in d['snapshots']:
  qs=s['queries'];assert len(qs)==12
  for q in qs:
   for z in q['rows']:
    validate_score(z);assert z['correct_prefix']==(z['prefix']==q['targets'][:z['pos']])
  w=s['wave'];k=dict(wave=w,teacher=[],free=[],completions=sum(q['complete'] for q in qs if not q['teacher']),feasibility=s['feasibility'])
  for h in range(3):
   for t in (True,False):
    q=[next(q for q in qs if q['i']==i and q['history_index']==h and q['teacher']==t) for i in (0,1)]
    v=pair(q[0]['rows'][0],q[1]['rows'][0]);v['history_index']=h;v['decisions']=[x['decisions'] for x in q];v['complete']=[x['complete'] for x in q]
    k['teacher' if t else 'free'].append(v)
  train=[z for z in rows if z['wave']==w and z['pos']==0];assert len(train)==2
  k['training_onset']=[dict(i=r['i'],target=r['target'],fresh=r['fresh'],status=r['status'],pre_margin=r['pre']['margin'],post_margin=r['post']['margin'],pre_rival=r['pre']['rival'],post_rival=r['post']['rival'],rank_before=r['pre']['rank'],rank_after=r['post']['rank']) for r in sorted(train,key=lambda r:r['i'])]
  waves.append(k)
 assert [w['wave'] for w in waves]==[1,2,4,8,12]
 assert sum(q['ticks'] for s in d['snapshots'] for q in s['queries'])==d['extra_probe_ticks']
 phase={}
 for i in (0,1):
  rr=[r for r in rows if r['i']==i and r['pos']==0]
  phase[str(i)]=dict(scored=sum(r['status']=='scored' for r in rr),fresh=sum(r['fresh'] for r in rr),pre_correct=sum(r['fresh'] and r['pre']['argmax']==r['target'] for r in rr),post_correct=sum(r['fresh'] and r['post']['argmax']==r['target'] for r in rr),pre_rivals=[r['pre']['rival'] for r in rr],post_rivals=[r['post']['rival'] for r in rr])
 return dict(seed=d['seed'],physical_ticks=d['physical_ticks'],base_physical_ticks=d['base_physical_ticks'],extra_probe_ticks=d['extra_probe_ticks'],SLL=d['scored'],training_trace_count=len(rows),onset_training=phase,waves=waves)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 result=[]
 for f in a.paths:
  r=audit(json.loads(f.read_text()));r['receipt_sha256']=hashlib.sha256(f.read_bytes()).hexdigest();result.append(r)
 a.out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for r in result:
  print('seed',r['seed'],'ticks',r['physical_ticks'],'SLL',r['SLL'],'onset',r['onset_training'])
  for w in r['waves']:
   print('wave',w['wave'],'complete',w['completions'],'teacher',[(p['ranks'],[round(x,3) for x in p['full_margin']],round(p['D'],3),round(p['B'],3)) for p in w['teacher']],'free',[(p['fresh'],p['ranks'],[round(x,3) for x in p['full_margin']]) for p in w['free']],'feas',w['feasibility']['status'],w['feasibility'].get('delta_norm'))
