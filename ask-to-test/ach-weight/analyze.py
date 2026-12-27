"""Recompute paired exact generation and sensory feature identity from raw receipts."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(path):
 with gzip.open(path,'rt') as f:return {x['stage'] if x['stage']!='mode' else x['mode']:x for x in map(json.loads,f)}
def measure(rows,eos):
 counts=collections.Counter();pairs=collections.defaultdict(list)
 for r in rows:
  exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
  split=r['split'];counts[split+'_n']+=1;counts[split+'_exact']+=exact
  counts[split+'_'+r['kind']+'_n']+=1;counts[split+'_'+r['kind']+'_exact']+=exact
  counts['learned_eos']+=r['finish']=='learned_eos';counts['premature_eos']+=r['committed_ids']==[eos];counts['no_mesh_event']+=r['finish']=='no_mesh_event'
  if r['kind']=='relation':pairs[(split,r['pair'])].append(exact)
 for (split,_),v in pairs.items():
  assert len(v)==2;counts[split+'_relation_pairs']+=1;counts[split+'_relation_pairs_both']+=all(v)
 return counts
out={'source_sha':'fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);diagnostics=collections.defaultdict(collections.Counter);distances=collections.defaultdict(lambda:collections.defaultdict(list))
for seed in (43,97):
 previous=read(root.parent/'retention-scale'/f'cpu-16x1024-seed{seed}.jsonl.gz')
 diag=read(root.parent/'context-causality'/f'diag-seed{seed}.jsonl.gz')
 floor=read(root.parent/'context-causality'/f'fit-floor3-seed{seed}.jsonl.gz')
 consistent=read(root.parent/'context-causality'/f'fit-consistent-seed{seed}.jsonl.gz')
 stock_aliases={r['pair'] for r in diag['summary']['modes']['stock']['pairs'] if r['feature']['exact']}
 entry={'anchor_sha':previous['start']['initial_sha'],'diagnostic':{},'fit':{}}
 for mode in ('stock','floor3','consistent','ach3','floor3_ach3'):
  historical=mode in ('stock','floor3','consistent')
  d={'stock':previous,'floor3':floor,'consistent':consistent}[mode] if historical else read(root/f'fit-{mode}-seed{seed}.jsonl.gz')
  assert d['start']['initial_sha']==previous['start']['initial_sha'] and d['summary']['all_nonW_state_unchanged']
  s=d['A_plus_B_statistics'];assert s['exact_restore']
  stats=measure(s['rows'],previous['start']['eos'])
  base=previous if mode in ('stock','ach3','consistent') else floor
  baseby={r['key']:r for r in base['A_plus_B_statistics']['rows']}
  stats['same_ids_finish_as_matched_control']=sum((r['committed_ids'],r['finish'])==(baseby[r['key']]['committed_ids'],baseby[r['key']]['finish']) for r in s['rows'])
  for split in ('train','heldout'):
   stats[split+'_gains_vs_matched_control']=sum(r['split']==split and r['exact_eos'] and not baseby[r['key']]['exact_eos'] for r in s['rows'])
   stats[split+'_losses_vs_matched_control']=sum(r['split']==split and not r['exact_eos'] and baseby[r['key']]['exact_eos'] for r in s['rows'])
  stats['teacher_eventful']=sum(step['event'] for fam in ('A','B') for row in d['capture_'+fam]['rows'] for step in row['steps'])
  stats['teacher_total']=sum(len(row['steps']) for fam in ('A','B') for row in d['capture_'+fam]['rows'])
  tot[mode].update(stats);entry['fit'][mode]=dict(stats)
  if historical:
   rows=diag[mode]['rows']
  else:
   rows=[dict(r,feature=r['steps'][0]['feature'],presented=r['steps'][0]['presented'],event=r['steps'][0]['event'],target=r['steps'][0]['target']) for fam in ('A','B') for r in d['capture_'+fam]['rows']]
  control_diag='floor3' if mode=='floor3_ach3' else 'stock'
  controlby={r['key']:r for r in diag[control_diag]['rows']}
  by=collections.defaultdict(list);features=collections.defaultdict(list)
  for r in rows:
   by[r['pair']].append(r)
   if r['event']:features[r['feature']['sha']].append(r['target'])
  counts={'eventful':sum(r['event'] for r in rows),'feature_ceiling':sum(max(collections.Counter(v).values()) for v in features.values()),'paired':len(by),'query_aliases':0,'joint_event_pairs':0,'feature_aliases':0,**{k+'_same_control':sum(r[k]['sha']==controlby[r['key']][k]['sha'] for r in rows) for k in ('raw','native_pole','query','presented','feature')}}
  for pair,(a,b) in by.items():
   both=a['event'] and b['event'];counts['joint_event_pairs']+=both;counts['query_aliases']+=a['query']['sha']==b['query']['sha'];counts['feature_aliases']+=both and a['feature']['sha']==b['feature']['sha']
   if pair in stock_aliases:
    for k in ('query','feature'):distances[mode][k].append(float(np.linalg.norm(np.array(a[k]['values'])-np.array(b[k]['values']))))
  diagnostics[mode].update(counts);entry['diagnostic'][mode]=counts
 out['seeds'][str(seed)]=entry
out['aggregate']={'diagnostics':{k:dict(v) for k,v in diagnostics.items()},'fit':{k:dict(v) for k,v in tot.items()},'previously_colliding_pair_l2':{m:{k:{'min':min(v),'median':statistics.median(v),'max':max(v)} for k,v in vs.items()} for m,vs in distances.items()}}
out['comparison_controls']={'diagnostics':{'stock':'stock','floor3':'stock','consistent':'stock','ach3':'stock','floor3_ach3':'floor3'},'fit':{'stock':'stock','floor3':'floor3','consistent':'stock','ach3':'stock','floor3_ach3':'floor3'}}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
