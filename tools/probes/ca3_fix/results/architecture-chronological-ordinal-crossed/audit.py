import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for s in (2203,2213):
 tag=f'{s}-opposite';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete' and next(z for z in n if z['stage']=='historical_gate')['exact']==16
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 for z in tr)
 rows=[z for z in n if z['stage']=='free'];assert len(rows)==80 and sum(z['stage']=='restore'and z['exact']for z in n)==5
 def stat(rr):
  g=collections.defaultdict(list)
  for z in rr:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
  assert len(rr)==16
  return {'exact':sum(z['row']['exact_eos']for z in rr),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rr),'available':sum(z['row']['full_rank'][0]['eventful']for z in rr),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout'and all(z['row']['exact_eos']for z in v)for v in g.values()),'focus_qualified':sum(bool(z['row']['distributions'][0].get('aggregation')and z['row']['distributions'][0]['aggregation'].get('focus_qualified'))for z in rr)}
 panels={label:stat([z for z in rows if z['label']==label])for label in ('initial','after_A360','cross_equal','cross_focus','cross_return')}
 out[tag]={'free':80,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(c['updated']for z in tr for c in z['credits']),'historical_gate':next(z for z in n if z['stage']=='historical_gate'),'panels':panels,'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
