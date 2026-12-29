"""Independent scalar checks and descriptive full factorial contrasts."""
import argparse,hashlib,itertools,json,math,statistics
from pathlib import Path
NAMES=('episodic','tdr','ca3')
ZERO=hashlib.sha256(bytes(64*4)).hexdigest()
def load(p):return json.loads(p.read_text())
def effect(values):
 return {n:sum(values[m|1<<j]-values[m] for m in range(8) if not m&(1<<j))/4 for j,n in enumerate(NAMES)}
def interactions(values):
 return {NAMES[j]+'×'+NAMES[k]:sum(values[m|1<<j|1<<k]-values[m|1<<j]-values[m|1<<k]+values[m] for m in range(8) if not m&((1<<j)|(1<<k)))/2 for j,k in itertools.combinations(range(3),2)}
def verify_pair(r,p,prior_sha):
 assert r['exact_prior_receipt'] and r['prior_sha256']==prior_sha and r['native_W_sha']==p['snapshots'][-1]['state']['W'];assert r['masks']=={'episodic':1,'tdr':2,'ca3':4}
 events={tuple(z['key']):z for z in p['events']};train={(z['case'],z['pos']):z for z in r['train_keys']};assert len(train)==7
 for (i,pos),z in train.items():assert z['read_sha']==events[(r['boundary']+1,i,pos)]['read_sha'] and z['target']==events[(r['boundary']+1,i,pos)]['target']
 original={(q['i'],q['history_index'],q['teacher']):q for q in p['snapshots'][-1]['queries']};trials={};by={};extra=0;observations=0;zero_checks=0
 for q in r['trials']:
  m,i,h,t=q['mask'],q['i'],q['history'],q['teacher'];key=(m,i,h,t);assert key not in trials and 0<=m<8 and (i,h,t) in original;trials[key]=q;extra+=q['ticks'] if m else 0
  prior=original[(i,h,t)];assert q['ticks']>=0
  if m==0:
   assert q['decisions']==prior['decisions'] and q['complete']==prior['complete'] and q['ticks']==prior['ticks'];assert [x['score'] for x in q['rows']]==prior['rows']
  if t:assert len(q['rows'])==len(prior['rows']) and not q['complete']
  for x in q['rows']:
   s=x['score'];assert x['pos']==s['pos'] and x['prefix']==s['prefix'] and x['read_sha']==s['read_sha'] and x['input_sha']==s['input_sha'] and x['logit_sha']==s['logit_sha'] and x['fresh']==s['fresh'];assert len(x['tick_ids'])>0
   for j,n in enumerate(NAMES):
    if m&(1<<j):assert x['effective'][n]['norm']==0 and x['effective'][n]['sha']==ZERO;zero_checks+=1
    else:assert x['raw'][n]==x['effective'][n]
   if t:
    assert s['correct_prefix'] and (i,s['pos']) in train and x['train_read_sha']==train[(i,s['pos'])]['read_sha'] and x['train_raw']==train[(i,s['pos'])]['raw'];by[(m,i,h,s['pos'])]=x;observations+=1
 assert len(trials)==96 and extra==r['extra_factorial_ticks'] and r['physical_ticks']==r['native_replay_ticks']+extra and r['SLL']==p['scored']
 before=[trials[(0,i,h,False)]['complete'] for i in range(2) for h in range(3)];arms={};teacher_keys=[k[1:] for k in by if k[0]==0];common=[k for k in teacher_keys if all(by[(m,*k)]['fresh'] for m in range(8))]
 for m in range(8):
  free=[trials[(m,i,h,False)] for i in range(2) for h in range(3)];ok=[q['complete'] for q in free];te=[by[(m,*k)] for k in teacher_keys];control=[by[(0,*k)] for k in teacher_keys];arm=dict(free=sum(ok),short=sum(ok[:3]),long=sum(ok[3:]),free_vector=ok,retained=sum(old and new for old,new in zip(before,ok)),new=sum(not old and new for old,new in zip(before,ok)),lost=sum(old and not new for old,new in zip(before,ok)),teacher_positive=sum(x['fresh'] and x['score']['margin']>0 for x in te),teacher_physical=sum(x['fresh'] for x in te),teacher_eventless=sum(not x['fresh'] for x in te),teacher_rows=len(te),teacher_margin_common_mean=statistics.mean(by[(m,*k)]['score']['margin'] for k in common) if common else None,teacher_margin_common_sum=sum(by[(m,*k)]['score']['margin'] for k in common),teacher_common_count=len(common),changed_teacher_read=sum(x['read_sha']!=y['read_sha'] for x,y in zip(te,control)),changed_teacher_input=sum(x['input_sha']!=y['input_sha'] for x,y in zip(te,control)),free_eventless=sum(not x['fresh'] for q in free for x in q['rows']),free_scored=sum(x['fresh'] for q in free for x in q['rows']),free_rows=sum(len(q['rows']) for q in free),free_decisions=[q['decisions'] for q in free]);arms[str(m)]=arm
 failures=[]
 for i,h in itertools.product(range(2),range(3)):
  q=trials[(0,i,h,False)]
  if q['complete']:continue
  bad=next((x for x in q['rows'] if x['score']['correct_prefix'] and x['score'].get('target') is not None and x['score']['argmax']!=x['score']['target']),None)
  if bad is None:continue
  pos=bad['pos'];b=by[(0,i,h,pos)];assert b['logit_sha']==bad['logit_sha'];curve=[]
  for m in range(8):
   x=by[(m,i,h,pos)];curve.append(dict(mask=m,margin=x['score']['margin'],fresh=x['fresh'],argmax=x['score']['argmax'],rival=x['score']['rival'],free_complete=trials[(m,i,h,False)]['complete'],raw_norms={n:z['norm'] for n,z in x['raw'].items()},effective_norms={n:z['norm'] for n,z in x['effective'].items()},ca3_status=x['ca3_trace_status'],ca3_swr_status=x['ca3_swr_status'],ca3_resonance=x['ca3_resonance'],episode_status=x['episode_status'],input_cmp=x.get('baseline_physical_cmp'),zone_mass=x['zone_mass']))
  failures.append(dict(i=i,history=h,pos=pos,target=bad['score']['target'],train_cmp=b['actual_train_cmp'],train_raw=b['train_raw'],train_ca3_status=b['train_ca3_trace_status'],train_ca3_swr_status=b['train_ca3_swr_status'],train_episode_status=b['train_episode_status'],curve=curve))
 return dict(seed=r['seed'],boundary=r['boundary'],physical_ticks=r['physical_ticks'],native_replay_ticks=r['native_replay_ticks'],extra_factorial_ticks=r['extra_factorial_ticks'],SLL=r['SLL'],trials=len(trials),teacher_observations=observations,zero_checks=zero_checks,common_teacher_count=len(common),cache=r['cache'],arms=arms,failures=failures,free_effect=effect({m:arms[str(m)]['free'] for m in range(8)}),free_interactions=interactions({m:arms[str(m)]['free'] for m in range(8)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--online',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in (302,304):
  for b in (2,8):
   path=a.online/f'{seed}_{b}_direction.json';r=load(a.dir/f'{seed}_{b}.json');rows.append(verify_pair(r,load(path),hashlib.sha256(path.read_bytes()).hexdigest()))
 keys=('free','short','long','retained','new','lost','teacher_positive','teacher_physical','teacher_eventless','teacher_rows','teacher_common_count','teacher_margin_common_sum','changed_teacher_read','changed_teacher_input','free_eventless','free_scored','free_rows');arms={str(m):{k:sum(r['arms'][str(m)][k] for r in rows) for k in keys} for m in range(8)}
 for v in arms.values():v['teacher_margin_common_mean']=v['teacher_margin_common_sum']/max(1,v['teacher_common_count'])
 result=dict(rows=rows,arms=arms,physical_ticks=sum(r['physical_ticks'] for r in rows),native_replay_ticks=sum(r['native_replay_ticks'] for r in rows),extra_factorial_ticks=sum(r['extra_factorial_ticks'] for r in rows),SLL=sum(r['SLL'] for r in rows),trials=sum(r['trials'] for r in rows),teacher_observations=sum(r['teacher_observations'] for r in rows),zero_checks=sum(r['zero_checks'] for r in rows),common_teacher_count=sum(r['common_teacher_count'] for r in rows),free_effect=effect({m:arms[str(m)]['free'] for m in range(8)}),free_interactions=interactions({m:arms[str(m)]['free'] for m in range(8)}),common_margin_effect=effect({m:arms[str(m)]['teacher_margin_common_mean'] for m in range(8)}),common_margin_interactions=interactions({m:arms[str(m)]['teacher_margin_common_mean'] for m in range(8)}))
 (a.dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print({k:v for k,v in result.items() if k not in ('rows','arms')})
 for m,v in arms.items():print('mask',m, {k:round(x,6) if isinstance(x,float) else x for k,x in v.items()})
 for r in rows:
  print('pair',r['seed'],r['boundary'],'free',[r['arms'][str(m)]['free'] for m in range(8)],'common',r['common_teacher_count'],'cache',r['cache']);print('  short/long',[(r['arms'][str(m)]['short'],r['arms'][str(m)]['long']) for m in range(8)])
  for f in r['failures']:
   print('  failure',f['i'],f['history'],f['pos'],f['target'],'margin',[round(z['margin'],5) if z['fresh'] else None for z in f['curve']],'free',[int(z['free_complete']) for z in f['curve']],'train common',f['train_cmp'].get('shared'),'J',f['train_cmp'].get('jaccard'),'aff',f['train_cmp'].get('common_afferent',{}))
