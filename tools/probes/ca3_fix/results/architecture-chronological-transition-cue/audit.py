import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for seed in (2203,2213):
 ref=None
 for arm in ('neutral','sham','transition'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';start=n[0];tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 for z in tr)
  sig=(start['owner'],start['cases'],start['source_fit'],[z['schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
  def stats(rows):
   assert len(rows)==16;g=collections.defaultdict(list)
   for z in rows:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
   return {'exact':sum(z['row']['exact_eos']for z in rows),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rows),'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout' and all(z['row']['exact_eos']for z in v)for v in g.values()),'source_support':sum(bool(z['mods'] and z['mods'][0]['supported'])for z in rows),'q_values':[z['mods'][0]['q']if z['mods']else None for z in rows]}
  rows=[z for z in n if z['stage']=='free'];assert len(rows)==32 and sum(z['stage']=='state_restore'and z['exact']for z in n)==2
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'train_source_support':[sum(x['supported']for x in z['mods'])for z in tr],'train_mod_counts':[len(z['mods'])for z in tr],'panels':{label:stats([z for z in rows if z['label']==label])for label in ('initial','after_training')},'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
