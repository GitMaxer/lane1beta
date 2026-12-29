import json,sys,collections,gzip
from pathlib import Path
w=Path(__file__).parent;out={}
for s in (2213,):
 ref=None
 for arm in ('equal','focus','opposite'):
  tag=f'{s}-{arm}';n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete'
  t=[z for z in n if z['stage']=='train'];assert len(t)==3 and all(len(z['credits'])==24 and len(z['actual_motor'])==12 for z in t)
  sig=(n[0]['owner'],n[0]['cases'],n[0]['ordinal_source'],[z['actual_schedule']for z in t]);assert ref is None or sig==ref;ref=sig
  def motor(x):
   assert len(x['calls'])==len(x['poles'])+1 and all(z['actual_sha']==x['poles'][i]==z['original_sha'] for i,z in enumerate(x['calls'][:-1])) and x['calls'][-1]['motor']
   ix=x['motor_source_index'];native=x['native_motor_index']
   if x['qualified']:
    assert x['ordinal'] is not None;expect=x['ordinal']['index']if arm=='focus'else 1-x['ordinal']['index']if arm=='opposite'else native;assert ix==expect
   else:assert ix==native
   if ix==native:assert x['calls'][-1]['actual_sha']==x['calls'][-1]['original_sha']
   return {'qualified':x['qualified'],'changed':x['calls'][-1]['actual_sha']!=x['calls'][-1]['original_sha'],'source':ix,'ticks':sum(z['after']-z['before']for z in x['calls'])}
  tr=[motor(x)for z in t for x in z['actual_motor']]
  rr=[z for z in n if z['stage']=='free'];assert len(rr)==32 and sum(z['stage']=='restore'and z['exact']for z in n)==2
  panels={}
  for lab in ('initial','after_A360'):
   q=[z for z in rr if z['label']==lab];assert len(q)==16
   g=collections.defaultdict(list);m=[]
   for z in q:
    r=z['row'];g[r['pair']].append(r);assert r['full_rank'][0]['full_vocabulary_count']==50257
    m.extend(motor(x)for x in r['motor_receipts'])
   panels[lab]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'both':sum(len(v)==2 and all(r['exact_eos']for r in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['split']=='heldout'and all(r['exact_eos']for r in v)for v in g.values()),'motor':m}
  h=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-chronological-ordinal-focus'/f'{s}-equal-results'/f'{s}-equal-main.jsonl.gz','rt')));prior=[z for z in h if z['stage']=='free'and z['label']=='after_A360'];after=[z for z in rr if z['label']=='after_A360'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
  historical=sum(x['case']==y['case']and all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(after,prior))
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rr),'train_ticks':sum(z['ticks']for z in t),'updates':sum(c['updated']for z in t for c in z['credits']),'train_motor':tr,'panels':panels,'historical_equal_raw':historical,'historical_equal_W':n[-1]['owner']['W']==h[-1]['owner']['W'],'historical_equal_bank':n[-1]['owner']['bank']==h[-1]['owner']['bank'],'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
