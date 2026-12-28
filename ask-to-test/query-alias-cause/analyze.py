"""Recompute actual BPE-filter/CA3-fallback equality and native/consistent physical decision parity."""
import argparse,collections,gzip,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args()
rows={}
for f in a.inputs:
 with (gzip.open(f,'rt')if str(f).endswith('.gz')else open(f))as x:rs=[json.loads(l)for l in x]
 assert rs[-1]['stage']=='summary' and rs[-1]['exact_owner_restore']
 for r in rs:
  if r['stage']=='case':rows[(r['seed'],r['mode'],r['key'])]=r
pairs=[]
def trace(r,path):return [z for z in r['trace']if z['path']==path]
def check(seed,mode,left,right,kind):
 a,b=rows[(seed,mode,left)],rows[(seed,mode,right)]
 pa,pb=[trace(r,'prep_input')[0]for r in (a,b)]
 ca,cb=[trace(r,'clause_content')[0]for r in (a,b)]
 da,db=[[z for z in trace(r,'dense_stimulus')if z['phase']=='prep']for r in (a,b)]
 xa,xb=[trace(r,'native_cleanup')for r in (a,b)]
 assert len(da)==len(db)==len(xa)==len(xb)==2
 assert all(not x['actual_pole_candidates']for x in xa+xb)
 assert da[-1]['sha']==xa[-1]['input_sha'] and db[-1]['sha']==xb[-1]['input_sha']
 return {'seed':seed,'mode':mode,'kind':kind,'left':left,'right':right,
  'raw_input_distinct':pa['raw_query_sha']!=pb['raw_query_sha'],'actual_BPE_distinct':pa['text_ids']!=pb['text_ids'],
  'clause_ids_distinct':ca['retained_ids']!=cb['retained_ids'],'first_dense_distinct':da[0]['sha']!=db[0]['sha'],
  'fallback_ids_equal':da[-1]['ids']==db[-1]['ids'],'fallback_pieces_left':da[-1]['pieces'],'fallback_pieces_right':db[-1]['pieces'],
  'fallback_dense_equal':da[-1]['sha']==db[-1]['sha'],'returned_query_equal':a['query_sha']==b['query_sha'],'feature_equal':a['feature_sha']==b['feature_sha'],
  'score_equal':a['score_sha']==b['score_sha'],'actual_decision_equal':a['native_committed_ids']==b['native_committed_ids'],'left_eventful':a['eventful'],'right_eventful':b['eventful']}
for seed in sorted(set(k[0]for k in rows)):
 for mode in ('native','consistent'):
  for j in range(4):
   for r in (0,1):pairs.append(check(seed,mode,f'lexical-0-{j}-{r}',f'lexical-4-{j}-{r}','mug-vase'))
  for j,color in [(0,0),(1,2)]:
   for obj in ('hat','cup','scarf','frame'):pairs.append(check(seed,mode,f'lexical-0-{color}-0',f'control-{obj}-{j}',f'mug-{obj}'))
out={}
for x in pairs:
 s=out.setdefault(x['mode']+'/'+x['kind'],collections.Counter());s['pairs']+=1
 for k,v in x.items():
  if type(v)is bool:s[k]+=v
print(json.dumps({'actual_native_cases':len(rows),'actual_physical_ticks':sum(r['physical_ticks']for r in rows.values()),'paired':pairs,'summary':out},indent=2))
