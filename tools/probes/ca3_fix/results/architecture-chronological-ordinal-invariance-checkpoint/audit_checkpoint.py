import json,sys,collections,gzip
from pathlib import Path
w=Path(__file__).parent;out={}
for seed in (2213,):
 for policy in ('fixed','mixed','blocked'):
  tag=f'{seed}-{policy}';n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete' and n[0]['train_policy']==policy
  h=next(z for z in n if z['stage']=='historical_gate');assert policy!='fixed' or h['exact']==16 and h['W_exact'] and h['bank_exact']
  t=[z for z in n if z['stage']=='train'];assert len(t)==3 and all(len(z['credits'])==24 and len(z['training_modes'])==len(z['actual_schedule'])==len(z['actual_train_select'])==len(z['actual_train_aggregation'])==12 for z in t)
  exposure=collections.defaultdict(collections.Counter);qualified=collections.Counter()
  for z in t:
   for case,m,agg in zip(z['actual_schedule'],z['training_modes'],z['actual_train_aggregation']):
    assert agg['arm']==m;exposure[case][m]+=1;qualified[m]+=bool(agg['focus_qualified'])
  assert len(exposure)==4 and all(count==({'opposite':9}if policy=='fixed'else {'equal':3,'focus':3,'opposite':3})for count in exposure.values())
  rr=[z for z in n if z['stage']=='free'];assert len(rr)==80 and sum(z['stage']=='restore'and z['exact']for z in n)==5
  def stat(rows):
   g=collections.defaultdict(list)
   for z in rows:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
   assert len(rows)==16
   return {'exact':sum(z['row']['exact_eos']for z in rows),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rows),'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout'and all(z['row']['exact_eos']for z in v)for v in g.values())}
  labels=('initial','after_A360','cross_equal','cross_focus','cross_return')
  panels={l:stat([z for z in rr if z['label']==l])for l in labels}
  cross=collections.defaultdict(list)
  for z in rr:
   if z['label'] in ('after_A360','cross_equal','cross_focus'):cross[z['row']['pair']].append(z)
  assert len(cross)==8 and all(len(v)==6 for v in cross.values())
  out[tag]={'free':80,'train_ticks':sum(z['ticks']for z in t),'eval_ticks':sum(z['row']['physical_ticks']for z in rr),'updates':sum(c['updated']for z in t for c in z['credits']),'panels':panels,'all_orientation_joint':sum(all(z['row']['exact_eos']for z in v)for v in cross.values()),'all_orientation_joint_heldout':sum(v[0]['row']['split']=='heldout' and all(z['row']['exact_eos']for z in v)for v in cross.values()),'planned_exposure':exposure,'actual_qualified':qualified,'guard':(w/f'{tag}-guard.log').read_text(),'historical':h,'initial_owner':n[0]['owner'],'schedule':[z['actual_schedule']for z in t]}
for seed in (2213,):
 b=out[f'{seed}-fixed'];assert all(out[f'{seed}-{r}']['initial_owner']==b['initial_owner'] and out[f'{seed}-{r}']['schedule']==b['schedule']for r in ('mixed','blocked'))
print(json.dumps(out,indent=2))
