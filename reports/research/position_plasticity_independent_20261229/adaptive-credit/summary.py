"""Audit adaptive schedule decisions, shifted controls, actual native output and dose."""
import argparse,collections,hashlib,json,math
from pathlib import Path
G,Q,P,EOS=11376,5897,3108,50256
def proposal(a,on,cont,mode):
 if on is None or cont is None:return a
 u=max(0.,.1-on);v=max(0.,.1-cont)
 if mode.startswith("fast"):return max(.25,min(.75,a+.125*(u-v)/(u+v+.05)))
 return .5*a+.5*(.5+.25*(u-v)/(u+v+.05))
def summary(d):
 assert d['rollback_verified'] and len(d['schedule'])==len(d['feedback'])==len(d['snapshots'])==12
 assert len(d['events'])==84 and sum(z['used'] for z in d['events'])==len(d['trace'])==d['scored']
 keys=[tuple(z['key']) for z in d['events']];assert len(set(keys))==84 and all(b['tick']>a['tick'] for a,b in zip(d['events'],d['events'][1:]))
 for w,z in enumerate(d['schedule'],1):
  assert z['wave']==w and all(abs(v-1)<1e-10 for v in z['nominal'].values())
  a=z['shares'][str(G)];f=d['feedback'][w-1];q=f['feedback'][str(G)];assert f['wave']==w and q['old']==a and .25<=a<=.75
  assert abs(q['proposed']-proposal(a,*q['margins'],d['mode']))<1e-12
  for rows,m in zip(q['evidence'],q['margins']):
   assert rows and (None if not all(r['fresh'] for r in rows) else min(r['margin'] for r in rows))==m
  if d['mode'] in ('adaptive','fast') and w<12:assert d['schedule'][w]['shares'][str(G)]==q['proposed']
  if d['mode'] in ('adaptive','fast') and w==1:assert a==(.5 if d['mode']=='adaptive' else .75)
 for e,r in zip([z for z in d['events'] if z['used']],d['trace']):
  w,i,p=e['key'];assert (w,i,p,e['target'])==(r['wave'],r['i'],r['pos'],r['target']) and e['fresh'] and e['status']=='scored' and e['onset']==(p==0)
  assert e['actual_w_norm']==r['actual_update_norm'] and e['read_sha']==r['read_sha']
  expected=(d['schedule'][w-1]['shares'][str(G)] if p==0 else 1-d['schedule'][w-1]['shares'][str(G)]) if r['target']==G else .5 if r['target']==P else 1.
  assert abs(r['factor']-expected)<1e-12
 snapshots=[]
 for s in d['snapshots']:
  wave=s['wave'];qs=s['queries'];assert len(qs)==(12 if wave in (2,4,8,12) else 2)
  vs=[q for q in qs if not q['teacher']]
  if not vs:continue
  rows=[]
  for q in vs:
   z=q['rows'][0];assert z['pos']==0 and z['correct_prefix']
   rows.append(dict(i=q['i'],history=q['history_index'],complete=q['complete'],decisions=q['decisions'],fresh=z['fresh'],rank=z['rank'],margin=z['margin'],target=z['target'],rival=z['rival'],argmax=z['argmax']))
  continuation=[]
  for q in qs:
   if q['teacher'] and q['i']==1:
    z=next(r for r in q['rows'] if r['pos']==1);assert z['target']==G and z['correct_prefix']
    continuation.append(dict(history=q['history_index'],fresh=z['fresh'],margin=z['margin'],rival=z['rival'],rank=z['rank']))
  snapshots.append(dict(wave=wave,short=sum(q['complete'] for q in rows if q['i']==0),long=sum(q['complete'] for q in rows if q['i']==1),onset_eventful=sum(q['fresh'] for q in rows),onset_correct=sum(q['fresh'] and q['argmax']==q['target'] for q in rows),rows=rows,continuation=continuation))
 assert sum(q['ticks'] for s in d['snapshots'] for q in s['queries'])==d['extra_probe_ticks']
 phase={}
 for label,check in [('garden_onset',lambda r:r['target']==G and r['pos']==0),('garden_continuation',lambda r:r['target']==G and r['pos']>0)]:
  rs=[r for r in d['trace'] if check(r)];phase[label]=dict(count=len(rs),norm=sum(r['actual_update_norm'] for r in rs),factor_sum=sum(r['factor'] for r in rs),gain_sum=sum(r['gain'] for r in rs))
 return dict(seed=d['seed'],mode=d['mode'],physical_ticks=d['physical_ticks'],extra_probe_ticks=d['extra_probe_ticks'],SLL=d['scored'],event_count=len(d['events']),dose=sum(r['actual_update_norm'] for r in d['trace']),phase_dose=phase,schedule=[z['shares'][str(G)] for z in d['schedule']],feedback=[z['feedback'][str(G)] for z in d['feedback']],snapshots=snapshots,owner_base_sha=d['post']['owners_sha'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--all',action='store_true');a=p.parse_args()
 result=[]
 for seed in (302,304):
  ds=[]
  for mode in (('adaptive','shift','fast','fastshift') if a.all else ('adaptive','shift')):
   f=a.dir/f'{seed}_{mode}.json';d=json.loads(f.read_text());r=summary(d);r['receipt_sha256']=hashlib.sha256(f.read_bytes()).hexdigest();result.append(r);ds.append(d)
  for i in range(0,len(ds),2):
   ab=[z['shares'][str(G)] for z in ds[i]['schedule']];sh=[z['shares'][str(G)] for z in ds[i+1]['schedule']]
   assert sh==ab[3:]+ab[:3] and math.isclose(sum(sh),sum(ab),rel_tol=0,abs_tol=1e-12)
   assert ds[i]['initial']==ds[i+1]['initial'] and ds[i]['rng']==ds[i+1]['rng']
 (a.dir/'summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for r in result:
  print(r['seed'],r['mode'],'ticks',r['physical_ticks'],'SLL',r['SLL'],'dose',r['dose'],'schedule',[round(x,4) for x in r['schedule']])
  for s in r['snapshots']:print('wave',s['wave'],'short',s['short'],'long',s['long'],'onset',s['onset_correct'],'cont',[(x['rank'],round(x['margin'],3),x['fresh']) for x in s['continuation']])
