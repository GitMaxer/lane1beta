"""Audit matched physical replays and local secant responses, no derivative/closed-loop inference from offline crosses."""
import argparse,json,math,hashlib
from pathlib import Path
G,Q,P,EOS=11376,5897,3108,50256
def decompose(cs):
 assert [(z['read_stage'],z['W_stage']) for z in cs]==[(0,0),(0,1),(1,0),(1,1)]
 m=[z['margin'] for z in cs];assert all(math.isfinite(x) for x in m)
 terms=dict(total=m[3]-m[0],W_only=m[1]-m[0],read_only=m[2]-m[0],interaction=m[3]-m[2]-m[1]+m[0],rivals=[z['rival'] for z in cs],ranks=[z['rank'] for z in cs])
 assert abs(terms['total']-sum(terms[k] for k in ('W_only','read_only','interaction')))<1e-8
 return terms
def secant(vals):
 assert len(vals)==3
 if not all(z['fresh'] for z in vals):return dict(status='eventless_branch',fresh=[z['fresh'] for z in vals])
 m=[z['margin'] for z in vals];r=[z['rival'] for z in vals];f=[z['argmax'] for z in vals]
 return dict(status='finite_response',margins=m,secant=(m[2]-m[0])/.10,left=(m[1]-m[0])/.05,right=(m[2]-m[1])/.05,curvature=m[2]+m[0]-2*m[1],rival_changed=len(set(r))>1,winner_changed=len(set(f))>1,rivals=r,winners=f,nonmonotone=(m[1]-m[0])*(m[2]-m[1])<0)
def getrow(s,i,j,pos,teacher=True):
 q=next(x for x in s['queries'] if x['i']==i and x['history_index']==j and x['teacher']==teacher)
 r=next(z for z in q['rows'] if z['pos']==pos);return r
def metrics(d):
 assert d['prefix_exact'] and d['rollback_verified'] and len(d['snapshots'])==2 and len(d['cross'])==6
 b,a=d['snapshots'];assert b['wave']==d['boundary'] and a['wave']==d['boundary']+1
 assert len(d['events'])==7*(d['boundary']+1) and sum(x['used'] for x in d['events'])==d['scored']==len(d['trace'])
 for e,r in zip([z for z in d['events'] if z['used']],d['trace']):
  assert e['fresh'] and e['status']=='scored' and e['key']==[r['wave'],r['i'],r['pos']] and e['target']==r['target'] and e['actual_w_norm']==r['actual_update_norm']
  if r['wave']==a['wave']:
   want=(d['share'] if r['pos']==0 else 1-d['share']) if r['target']==G else .5 if r['target']==P else 1.
   assert abs(want-r['factor'])<1e-12
 assert b['state']['vocab_sha']==a['state']['vocab_sha'] and b['state']['owners_sha']==a['state']['owners_sha']
 pairs=[]
 for z in d['cross']:
  i,j,p=z['i'],z['history_index'],z['pos'];x=getrow(b,i,j,p);y=getrow(a,i,j,p)
  assert x['fresh']==z['fresh'][0] and y['fresh']==z['fresh'][1] and x['target']==y['target']==G
  row=dict(i=i,history=j,pos=p,before=dict(fresh=x['fresh'],margin=x['margin'],rival=x['rival'],rank=x['rank'],argmax=x['argmax']),after=dict(fresh=y['fresh'],margin=y['margin'],rival=y['rival'],rank=y['rank'],argmax=y['argmax']))
  if all(z['fresh']):
   assert z['cross'][0]['logit_sha']==x['logit_sha'] and z['cross'][3]['logit_sha']==y['logit_sha']
   assert abs(z['cross'][0]['margin']-x['margin'])<1e-7 and abs(z['cross'][3]['margin']-y['margin'])<1e-7
   row.update(decompose(z['cross']),read_cos=z['read_cos'])
  pairs.append(row)
 def cnt(s):
  q=[z for z in s['queries'] if not z['teacher']];assert len(q)==6
  return dict(short=sum(z['complete'] for z in q if z['i']==0),long=sum(z['complete'] for z in q if z['i']==1),onset_eventful=sum(z['rows'][0]['fresh'] for z in q),onset_correct=sum(z['rows'][0]['fresh'] and z['rows'][0]['argmax']==z['rows'][0]['target'] for z in q))
 # every eventful correct-prefix teacher position, including non-shared targets and EOS.
 other=[]
 for q0 in b['queries']:
  if not q0['teacher']:continue
  q1=next(q for q in a['queries'] if q['teacher'] and q['i']==q0['i'] and q['history_index']==q0['history_index'])
  for x,y in zip(q0['rows'],q1['rows']):
   assert x['target']==y['target'] and x['correct_prefix'] and y['correct_prefix']
   if x['target']!=G:other.append(dict(i=q0['i'],history=q0['history_index'],pos=x['pos'],target=x['target'],fresh=[x['fresh'],y['fresh']],margins=[x['margin'],y['margin']],rivals=[x['rival'],y['rival']],ranks=[x['rank'],y['rank']]))
 return dict(seed=d['seed'],boundary=d['boundary'],share=d['share'],physical_ticks=d['physical_ticks'],SLL=d['scored'],perturbation_updates=sum(r['wave']==a['wave'] for r in d['trace']),perturbation_dose=sum(r['actual_update_norm'] for r in d['trace'] if r['wave']==a['wave']),before=cnt(b),after=cnt(a),pairs=pairs,other=other,joint_clearance=min(z['after']['margin'] for z in pairs) if all(z['after']['fresh'] for z in pairs) else None)
def group(ds):
 assert sorted(d['share'] for d in ds)==[.65,.7,.75]
 ds=sorted(ds,key=lambda r:r['share']);seed=ds[0]['seed'];boundary=ds[0]['boundary'];b=ds[0]['snapshots'][0]
 assert all(d['seed']==seed and d['boundary']==boundary and d['snapshots'][0]==b and d['initial']==ds[0]['initial'] and d['rng']==ds[0]['rng'] for d in ds)
 hist=[[r for r in d['trace'] if r['wave']<=boundary] for d in ds];assert hist[0]==hist[1]==hist[2]
 ms=[metrics(d) for d in ds];rows=[]
 for i,p in enumerate(ms[0]['pairs']):
  a=[m['pairs'][i]['after'] for m in ms];row=dict(i=p['i'],history=p['history'],pos=p['pos'],**secant(a))
  local=[m['pairs'][i] for m in ms]
  if all('W_only' in z for z in local):
   row['fixed_read_margins']=[z['before']['margin']+z['W_only'] for z in local]
   row['old_W_new_read_margins']=[z['before']['margin']+z['read_only'] for z in local]
   row['fixed_read_secant']=(row['fixed_read_margins'][2]-row['fixed_read_margins'][0])/.1
   row['old_W_new_read_secant']=(row['old_W_new_read_margins'][2]-row['old_W_new_read_margins'][0])/.1
  rows.append(row)
 return dict(seed=seed,boundary=boundary,matched_checkpoint=True,arms=ms,responses=rows,feasible_tested=[m['share'] for m in ms if m['joint_clearance'] is not None and m['joint_clearance']>0],full_correct=[m['share'] for m in ms if m['after']['short']==m['after']['long']==3])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--boundary',type=int,choices=(2,8));a=p.parse_args()
 result=[]
 for seed in (302,304):
  for b in ((a.boundary,) if a.boundary else (2,8)):
   ds=[json.loads((a.dir/f'{seed}_{b}_{k}.json').read_text()) for k in (65,70,75)];r=group(ds);r['receipt_sha256']={str(k):hashlib.sha256((a.dir/f'{seed}_{b}_{k}.json').read_bytes()).hexdigest() for k in (65,70,75)};result.append(r)
 (a.dir/('summary_'+str(a.boundary)+'.json' if a.boundary else 'summary.json')).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for g in result:
  print(g['seed'],g['boundary'],'feasible',g['feasible_tested'],'complete',g['full_correct'])
  for m in g['arms']:
   print(m['share'],'ticks',m['physical_ticks'],'SLL',m['SLL'],'before',m['before'],'after',m['after'],'clear',m['joint_clearance'],'dose',m['perturbation_dose'])
  for r in g['responses']:print(r['i'],r['history'],r.get('margins',r.get('fresh')),r.get('secant'),r.get('nonmonotone'),r.get('rival_changed'))
