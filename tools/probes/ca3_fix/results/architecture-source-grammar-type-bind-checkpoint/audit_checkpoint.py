import json,gzip,collections
from pathlib import Path
p=Path(__file__).parent;out={};ref=None
for arm in ('stock','additive','sham','typed'):
 n=list(map(json.loads,gzip.open(p/f'2333-{arm}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete';start=n[0];tr=[z for z in n if z['stage']=='train'];sig=(start['owner'],start['cases'],start['source_fit'],[z['schedule']for z in tr]);assert ref is None or sig==ref;ref=sig
 rows=[z for z in n if z['stage']=='free'and z['label']=='after_training'];assert len(rows)==16;g=collections.defaultdict(list)
 for z in rows:
  assert z['row']['full_rank'][0]['full_vocabulary_count']==50257 and z['mods']and z['mods'][0]['qualified'];g[z['row']['contrast']].append(z)
 def stat(rr):
  fs=[z['row']['full_rank'][0]for z in rr];return {'n':len(rr),'free_exact':sum(z['row']['exact_eos']for z in rr),'available':sum(x['eventful']for x in fs),'first_EOS':sum(x['winner_is_eos']for x in fs),'detached_target_top_non_EOS':sum(x['eventful']and (x['rank']==1 or x['rank']==2 and x['winner_is_eos'])for x in fs)}
 out[arm]={'final':stat(rows),'by_novelty':{k:stat(v)for k,v in g.items()},'negative_source_preflight':start['source_fit']['negative_preflight'],'terminal':True,'native_count_excluded':True}
print(json.dumps(out,indent=2))
