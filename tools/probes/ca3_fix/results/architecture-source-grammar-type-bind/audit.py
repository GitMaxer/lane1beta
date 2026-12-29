import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for seed in (2333,2339):
 ref=None
 for arm in ('stock','additive','sham','typed'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';start=n[0];tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 for z in tr)
  sig=(start['owner'],start['cases'],start['source_fit'],[z['schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
  cases={z['key']:z for z in start['cases']}
  def stat(rows):
   assert len(rows)==16;g=collections.defaultdict(list)
   for z in rows:
    g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
    for m in z['mods']:
     assert m['raw_ids']==cases[z['case']]['ids']
     if m['qualified']:assert m['source_match'][:2]==[cases[z['case']]['assignment'],cases[z['case']]['role']]
   return {'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'exact':sum(z['row']['exact_eos']for z in rows),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rows),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout'and all(z['row']['exact_eos']for z in v)for v in g.values()),'support':sum(bool(z['mods']and z['mods'][0]['qualified'])for z in rows),'first_eos':sum(z['row']['full_rank'][0]['eventful']and z['row']['full_rank'][0]['winner_is_eos']for z in rows),'target_top_non_eos_detached':sum(z['row']['full_rank'][0]['eventful']and (z['row']['full_rank'][0]['rank']==1 or z['row']['full_rank'][0]['rank']==2 and z['row']['full_rank'][0]['winner_is_eos'])for z in rows),'conditional_rank_receipts':[{'case':z['case'],'rank':z['row']['full_rank'][0]['rank'],'winner_is_eos':z['row']['full_rank'][0]['winner_is_eos'],'first_event':z['row']['full_rank'][0]['eventful']}for z in rows]}
  rows=[z for z in n if z['stage']=='free'];assert len(rows)==32 and sum(z['stage']=='state_restore'and z['exact']for z in n)==2
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'source_fit':start['source_fit'],'train_support':[sum(z['qualified']for z in x['mods'])for x in tr],'panels':{label:stat([z for z in rows if z['label']==label])for label in ('initial','after_training')},'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
