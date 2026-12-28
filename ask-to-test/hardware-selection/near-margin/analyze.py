"""Recompute natural full-vocabulary margin buckets and deduplicated candidate states."""
import collections,gzip,json
from pathlib import Path
p=Path(__file__).parent
out={}
for f in sorted(p.glob('seed*.jsonl.gz')):
 d=[json.loads(l)for l in gzip.open(f,'rt')]
 if d[0]['stage']!='start' or 'prompts' not in d[0]:continue
 assert d[-1]['status']=='completed' and d[-1]['exact_owner_restore']
 start=d[0];fit=next(r for r in d if r['stage']=='fitted');rows=[r for r in d if r['stage']=='case'];assert len(rows)==len(start['prompts'])==64
 assert [r['key']for r in rows]==[x['key']for x in start['prompts']]
 event=[r for r in rows if r['eventful']]
 for r in rows:
  if r['eventful']:
   s=r['top3_scores'];assert len(s)==3 and s[0]>=s[1]>=s[2]
   assert abs(s[0]-s[1]-r['margin'])<1e-6
   if r['native_committed_ids']:assert r['native_committed_ids'][0]==r['raw_argmax']
  else:assert r['margin'] is None and r['raw_argmax'] is None
 # Deduplicate score state rather than treating aliases of raw scores as distinct near-margin witnesses.
 score_groups=collections.defaultdict(list)
 feat_groups=collections.defaultdict(list)
 for r in event:
  score_groups[r['score_sha']].append(r);feat_groups[r['feature_sha']].append(r)
 representatives=[min(v,key=lambda x:(x['margin'],x['key']))for v in score_groups.values()]
 candidates=sorted(representatives,key=lambda x:(x['margin'],x['key']))[:5]
 out[str(start['seed'])]={'config':{f:start[f]for f in ('source_commit','runtime_source_sha','torch','shape','native_vocab','initial','initial_W_sha')},
    'fitted':fit,'eventful':len(event),'case_count':len(rows),'total_actual_ticks':sum(x['physical_ticks']for x in rows),
    'unique_score_states':len(score_groups),'unique_feature_states':len(feat_groups),'unique_query_states':len({r['query_sha']for r in event}),
    'per_prompt_margin_counts':{str(k):sum(x['margin']<=k for x in event)for k in start['predetermined_margin_buckets']},
    'unique_score_margin_counts':{str(k):sum(x['margin']<=k for x in representatives)for k in start['predetermined_margin_buckets']},
    'candidates':[x|{'same_score_prompt_keys':[y['key']for y in score_groups[x['score_sha']]]}for x in candidates]}
print(json.dumps(out,indent=2))
