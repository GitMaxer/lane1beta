import json,sys,collections
from pathlib import Path
w=Path(sys.argv[1]);out={}
for seed in tuple(map(int,sys.argv[2:])) or (2391,2393):
 ref=None
 for arm in ('neutral','true','swapped'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));assert n[-1]['status']=='complete'
  tr=[z for z in n if z['stage']=='train'];assert len(tr)==3 and all(len(z['schedule'])==12 and len(z['credits'])==24 for z in tr)
  sig=(n[0]['owner'],n[0]['cases'],n[0]['frames'],[z['schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
  rr=[z for z in n if z['stage']=='free'];assert len(rr)==32 and sum(z['stage']=='state_restore'and z['exact']for z in n)==2
  def pointer(m):
   if m['qualified']:
    assert m['source_receiver']!=m['other_receiver']
    assert m['selected']==(m['source_receiver']if arm=='true'else m['other_receiver']if arm=='swapped'else None)
   else:assert m['selected'] is None
  def prep_contract(z):
   assert len(z['mods'])==len(z['preps'])
   for m,p in zip(z['mods'],z['preps']):
    pointer(m);assert len(p['selection'])==1 and len(p['selection'][0]['original_poles'])==len(p['selection'][0]['actual_poles'])
    if len(p['poles'])>1:
     assert m['path']=='multipole' and m['original_poles']==p['selection'][0]['original_poles'] and m['actual_poles']==p['selection'][0]['actual_poles']==p['poles']
     if arm=='neutral' or not m['qualified']:assert m['actual_poles']==m['original_poles']
    else:assert m['path']=='single'
  tm=[m for z in tr for m in z['mods']];[prep_contract(z)for z in tr]
  panels={}
  for lab in ('initial','after_training'):
   q=[z for z in rr if z['label']==lab];assert len(q)==16;g=collections.defaultdict(list)
   for z in q:
    r=z['row'];assert r['full_rank'][0]['full_vocabulary_count']==50257;g[r['pair']].append(r);prep_contract(z)
   panels[lab]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'both':sum(len(v)==2 and all(r['exact_eos']for r in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['split']=='heldout'and all(r['exact_eos']for r in v)for v in g.values()),'source_support':sum(bool(z['mods']and z['mods'][0]['qualified'])for z in q)}
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'train_source_support':sum(m['qualified']for m in tm),'train_source_observed':len(tm),'train_multipole':sum(m['path']=='multipole'for m in tm),'train_multipole_changed':sum(m['path']=='multipole'and m['actual_poles']!=m['original_poles']for m in tm),'final_multipole':sum(m['path']=='multipole'for z in rr if z['label']=='after_training'for m in z['mods']),'final_multipole_changed':sum(m['path']=='multipole'and m['actual_poles']!=m['original_poles']for z in rr if z['label']=='after_training'for m in z['mods']),'panels':panels,'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
