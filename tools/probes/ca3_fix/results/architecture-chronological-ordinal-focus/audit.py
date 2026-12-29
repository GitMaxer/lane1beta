import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for seed in (2203,2213):
 ref=None
 for arm in ('equal','focus','opposite'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';start=n[0];tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 and len(z['actual_train_select'])==12 and len(z['actual_train_aggregation'])==12 for z in tr)
  sig=(start['owner'],start['cases'],start['ordinal_source'],[z['actual_schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
  def stats(rows):
   assert len(rows)==16;g=collections.defaultdict(list)
   for z in rows:
    r=z['row'];g[r['pair']].append(z);assert r['full_rank'][0]['full_vocabulary_count']==50257
   ag=[z['row']['distributions'][0].get('aggregation') if z['row'].get('distributions')else None for z in rows]
   return {'exact':sum(z['row']['exact_eos']for z in rows),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rows),'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout' and all(z['row']['exact_eos']for z in v)for v in g.values()),'actual_focus':[x for x in ag if x],'focus_qualified':sum(bool(x and x.get('focus_qualified'))for x in ag)}
  rows=[z for z in n if z['stage']=='free'];assert len(rows)==32 and sum(z['stage']=='restore'and z['exact']for z in n)==2
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(c['updated']for z in tr for c in z['credits']),'train_focus_qualified':[sum(x['focus_qualified']for x in z['actual_train_aggregation'])for z in tr],'train_actual':[z['actual_train_aggregation']for z in tr],'panels':{label:stats([z for z in rows if z['label']==label])for label in ('initial','after_A360')},'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
