"""Recompute exact free-generation outcomes and collision counts from receipts."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(path):
 with gzip.open(path,'rt') as f:return {x['stage'] if x['stage']!='mode' else x['mode']:x for x in map(json.loads,f)}
def summarize(panel,eos):
 counts=collections.Counter();pairs=collections.defaultdict(list)
 for r in panel['rows']:
  exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos'
  assert exact==r['exact_eos']
  split=r['split'];counts[split+'_n']+=1;counts[split+'_exact']+=exact
  counts[split+'_'+r['kind']+'_n']+=1;counts[split+'_'+r['kind']+'_exact']+=exact
  counts['learned_eos']+=r['finish']=='learned_eos';counts['premature_eos']+=r['committed_ids']==[eos];counts['no_mesh_event']+=r['finish']=='no_mesh_event'
  if r['kind']=='relation':pairs[(split,r['pair'])].append(exact)
 for (split,_),v in pairs.items():
  assert len(v)==2;counts[split+'_relation_pairs']+=1;counts[split+'_relation_pairs_both']+=all(v)
 return dict(counts)
out={'source_sha':'fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);diagnostics=collections.defaultdict(collections.Counter);distances=collections.defaultdict(lambda:collections.defaultdict(list))
for seed in (43,97):
 previous=read(root.parent/'retention-scale'/f'cpu-16x1024-seed{seed}.jsonl.gz')
 diag=read(root/f'diag-seed{seed}.jsonl.gz')
 assert diag['start']['anchor_sha']==previous['start']['initial_sha']
 assert diag['summary']['anchor_restored'] and diag['summary']['W_unchanged']
 entry={'anchor_sha':diag['start']['anchor_sha'],'diagnostic':{},'fit':{}}
 stock_aliases={r['pair'] for r in diag['summary']['modes']['stock']['pairs'] if r['feature']['exact']}
 for mode,s in diag['summary']['modes'].items():
  rows=diag[mode]['rows'];pairs=collections.defaultdict(list);features=collections.defaultdict(list)
  for r in rows:
   pairs[r['pair']].append(r)
   if r['event']:features[r['feature']['sha']].append(r['target'])
  counts={'eventful':sum(r['event'] for r in rows),'feature_ceiling':sum(max(collections.Counter(v).values()) for v in features.values()),'paired':len(pairs),'raw_equal':0,'raw_different':0,'fallback_equal':0,'pole_equal':0,'query_equal':0,'feature_equal':0,'eventful_pairs':0,'bindings_nonempty':sum(bool(r['bindings']) for r in rows)}
  for pair,(a,b) in pairs.items():
   both=a['event'] and b['event'];counts['eventful_pairs']+=both
   for k,v in [('raw_equal',a['raw']['sha']==b['raw']['sha']),('fallback_equal',a['fallback']['ids']==b['fallback']['ids']),('pole_equal',a['native_pole']['sha']==b['native_pole']['sha']),('query_equal',a['query']['sha']==b['query']['sha']),('feature_equal',both and a['feature']['sha']==b['feature']['sha'])]:counts[k]+=v
   if pair in stock_aliases:
    for k in ('query','feature'):distances[mode][k].append(float(np.linalg.norm(np.array(a[k]['values'])-np.array(b[k]['values']))))
  counts['raw_different']=len(pairs)-counts['raw_equal']
  assert counts['feature_equal']==s['feature_aliases'] and counts['feature_ceiling']==s['exact_feature_ceiling']
  diagnostics[mode].update(counts);entry['diagnostic'][mode]=counts
 eos=previous['start']['eos'];base=previous['A_plus_B_statistics'];baseby={r['key']:r['exact_eos'] for r in base['rows']}
 for mode in ('stock','floor3','consistent'):
  d=previous if mode=='stock' else read(root/f'fit-{mode}-seed{seed}.jsonl.gz')
  assert d['start']['initial_sha']==previous['start']['initial_sha'] and d['summary']['all_nonW_state_unchanged']
  s=d['A_plus_B_statistics'];assert s['exact_restore']
  stats=summarize(s,eos)
  for split in ('train','heldout'):
   stats[split+'_gains']=sum(r['split']==split and r['exact_eos'] and not baseby[r['key']] for r in s['rows'])
   stats[split+'_losses']=sum(r['split']==split and not r['exact_eos'] and baseby[r['key']] for r in s['rows'])
  stats['teacher_eventful']=sum(step['event'] for fam in ('A','B') for row in d['capture_'+fam]['rows'] for step in row['steps'])
  stats['teacher_total']=sum(len(row['steps']) for fam in ('A','B') for row in d['capture_'+fam]['rows'])
  tot[mode].update(stats);entry['fit'][mode]=stats
 out['seeds'][str(seed)]=entry
out['aggregate']={'diagnostics':{k:dict(v) for k,v in diagnostics.items()},'fit':{k:dict(v) for k,v in tot.items()},'previously_colliding_pair_l2':{m:{k:{'min':min(v),'median':statistics.median(v),'max':max(v)} for k,v in vs.items()} for m,vs in distances.items()}}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
