import json,gzip,collections,hashlib
from pathlib import Path
root=Path(__file__).parent;out={}
for s in (2237,2239):
 for arm in ('neutral','sham','color'):
  tag=f'{s}-{arm}';p=root/f'{tag}-results'/f'{tag}-main.jsonl.gz';g=collections.defaultdict(list)
  for z in map(json.loads,gzip.open(p,'rt')):
   if z['stage']=='free'and z['label']=='after_training':g[z['row']['pair']].append(z)
  rows=[]
  for key,q in g.items():
   low,high=sorted(q,key=lambda z:z['ctx']);assert low['mods'][0]['input_ids']==high['mods'][0]['input_ids']
   rows.append({'pair':key,'actual_ach':[z['mods'][0]['ach']for z in (low,high)],'same_raw':low['preps'][0]['raw_sha']==high['preps'][0]['raw_sha'],'same_chosen':low['preps'][0]['chosen_sha']==high['preps'][0]['chosen_sha'],'same_poles':low['preps'][0]['poles']==high['preps'][0]['poles'],'available':[z['row']['full_rank'][0]['eventful']for z in (low,high)],'exact':[z['row']['exact_eos']for z in (low,high)]})
  assert len(rows)==16
  out[tag]={'receipt_sha':hashlib.sha256(p.read_bytes()).hexdigest(),'pairs':rows,'same_chosen_different_access':sum(z['same_chosen'] and z['available'][0]!=z['available'][1]for z in rows),'both_exact':sum(all(z['exact'])for z in rows)}
print(json.dumps(out,indent=2))
