import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for seed in (2293,2297):
 ref=None
 for arm in ('prototype','residual','sham'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';start=n[0];tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['credits'])==24 for z in tr)
  sig=(start['owner'],start['cases'],start['source_fit'],[z['schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
  generated=start['source_fit']['dictionary'];rev=0;observed=0
  for word,entries in generated.items():
   for e in entries:
    if 'remove' not in e:observed+=1;continue
    old,new=e['remove'],e['append'];assert not new or word.endswith(new);back=(word[:-len(new)]if new else word)+old;assert back==e['base'];rev+=1
  case_ids={z['key']:z['ids']for z in start['cases']}
  generated=start['source_fit']['dictionary'];rev=0;observed=0
  for word,entries in generated.items():
   for e in entries:
    if 'remove' not in e:observed+=1;continue
    old,new=e['remove'],e['append'];assert not new or word.endswith(new);back=(word[:-len(new)]if new else word)+old;assert back==e['base'];rev+=1
  case_ids={z['key']:z['ids']for z in start['cases']}
  def stats(rows):
   assert len(rows)==16;g=collections.defaultdict(list)
   for z in rows:g[z['row']['pair'].rsplit('-',1)[0]].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
   return {k:{'n':len(v),'exact':sum(z['row']['exact_eos']for z in v),'available':sum(z['row']['full_rank'][0]['eventful']for z in v),'qualified':sum(bool(z['mods'] and z['mods'][0]['qualified'])for z in v),'prefix_support':sum(bool(z['mods']and z['mods'][0]['prefix_support'])for z in v),'transducer_support':sum(bool(z['mods']and z['mods'][0]['transducer_support'])for z in v)}for k,v in g.items()}
  rows=[z for z in n if z['stage']=='free'];assert all(not z['mods'] or z['mods'][0]['raw_ids']==case_ids[z['case']] for z in rows);assert len(rows)==32 and sum(z['stage']=='state_restore'and z['exact']for z in n)==2
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'source_fit':start['source_fit'],'reverse_rule_receipts':rev,'observed_surface_receipts':observed,'ambiguous_generated_surfaces':sum(len({e['family']for e in v})!=1 for v in generated.values()),'panels':{label:stats([z for z in rows if z['label']==label])for label in ('initial','after_training')},'guard':(W/f'{tag}-guard.log').read_text()}
# Matched realized residual/sham norm and source identity at actual full free receipts.
for seed in (2293,2297):
 a,b=[{(z['label'],z['case']):z['mods'][0]for z in map(json.loads,open(W/f'{seed}-{arm}-main.jsonl'))if z['stage']=='free'and z['mods'] and z['mods'][0]['qualified']}for arm in ('residual','sham')]
 common=set(a)&set(b);assert all(a[k]['delta_sha']==b[k]['delta_sha'] and abs(a[k]['applied_norm']-b[k]['applied_norm'])<1e-6 for k in common)
 for arm in ('residual','sham'):out[f'{seed}-{arm}']['matched_source_residual_norm']=len(common)
print(json.dumps(out,indent=2))
