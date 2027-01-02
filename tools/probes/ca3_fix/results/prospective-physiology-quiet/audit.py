"""Audit native free/teacher receipts, strict quiet2 gate and matched B evaluation."""
import collections,json,sys,statistics
from pathlib import Path
root=Path(sys.argv[1])
tags=('1921-balanced','1931-balanced')
def read(p):
 rows=[]
 for line in p.read_text().splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:pass
 return rows
def panels(receipts):
 pending=collections.defaultdict(list);valid={};restores={}
 for x in receipts:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  elif x['stage']=='restore':
   key=x['label'];rr=pending.pop(key)
   assert x['exact'] and len(rr)==x['n'] and len({r['case_id']for r in rr})==len(rr)
   assert all(d['full_vocabulary_count']==50257 for r in rr for d in r['full_rank'])
   valid[key]=rr;restores[key]=x
 return valid,restores,sum(map(len,pending.values()))
def m(rows,f):
 a=[r for r in rows if r['family']==f]
 out=[]
 for r in a:
  n=r.get('neural',[]);d=r['distributions'][0]
  out.append({'case':r['case_id'],'output':r['decision_ids'],'exact':r['exact_eos'],'available':r['full_rank'][0]['eventful'],'rank':r['full_rank'][0]['rank'],'margin':r['full_rank'][0]['margin'],'neural_steps':len(n),'pyr_spikes':sum(y['spikes']for y in n),'max_margin':max((y['max_voltage_margin']for y in n),default=None),'first_post_zone_atp':d['zone_atp'],'first_post_zone_ado':d['zone_ado'],'first_post_zone_load':d['zone_load']})
 return {'n':len(a),'exact':sum(x['exact_eos']for x in a),'heldout':sum(x['exact_eos']and x['split']=='heldout'for x in a),'available':sum(bool(x['full_rank'][0]['eventful'])for x in a),'rows':out,'pyr_spikes':sum(r['pyr_spikes']for r in out),'neural_steps':sum(r['neural_steps']for r in out),'mean_first_post_atp':statistics.mean(z for r in out for z in r['first_post_zone_atp'])if out else None}
def one(tag):
 n=read(root/(tag+'-main.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 if not n:return {'status':'no receipts','guard':(root/(tag+'-guard.log')).read_text()}
 v,r,partial=panels(n);tr=[x for x in n if x['stage']=='train'];cc=[x for x in c if x['stage']=='learn']
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 for t in tr:
  assert t['family']==('A'if t['wave']<=3 else 'B') and t['ticks']==120 and len(t['actual_schedule'])==12
  w=[x for x in cc if x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==24
  assert all(x['target']==y['target']and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 ints={x['label']:x for x in n if x['stage']=='intervention'}
 for x in n:
  if x['stage']!='intervention_restore':continue
  iv=ints[x['label']]
  assert x['exact'] and x['owner']==iv['before']
  if iv['qualified']:
   assert iv['durable_after']==iv['durable_before'] and iv['after']['clock']-iv['before']['clock']==iv['ticks']
   assert r[x['label']]['owner']==iv['after']
 gate=next((x for x in n if x['stage']=='A_gate'),None)
 if gate:
  pre=v['initial_quiet2'];post=v['after_A360_quiet2']
  assert gate['passed']==(len(pre)==8 and len(post)==16 and m(post,'A')['exact']==8 and bool({x['case_id']for x in post if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}-{x['case_id']for x in pre if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}))
  assert gate['passed'] or all(t['family']=='A'for t in tr)
  if any(t['family']=='B' for t in tr):
   assert gate['passed'] and v['preB_repeat']==v['after_A360'] and r['preB_repeat']['owner']==gate['owner']
 sources={stage:{'total':sum(x['stage']==stage for x in c),'unqualified':sum(x['stage']==stage and not x['qualified']for x in c)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(root/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'partial':partial,'eval_ticks':sum(x['physical_ticks'] for rows in v.values()for x in rows),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'train_waves':[{'wave':t['wave'],'family':t['family'],'updates':sum(z['updated']for z in t['credits']),'schedule':t['actual_schedule']}for t in tr],'panels':{lab:{f:m(rows,f)for f in ('A','B')}for lab,rows in v.items()},'gate':gate,'interventions':ints,'intervention_restores':sum(x['stage']=='intervention_restore'for x in n),'sources':sources,'summary':n[-1] if n[-1]['stage']=='summary'else None}
print(json.dumps({tag:one(tag)for tag in tags},indent=2,allow_nan=False))
