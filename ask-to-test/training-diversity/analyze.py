"""Recompute exact free selections, matched credit and target margins."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);margins=collections.defaultdict(list);cos=collections.defaultdict(list)
for seed in (173,191):
 cap=read(root/f'capture-seed{seed}.jsonl.gz');fit=read(root/f'fit-seed{seed}.jsonl.gz');assert cap['start']==fit['start'] and cap['summary']['all_restored'] and fit['summary']['status']=='completed'
 st=cap['start'];eos=st['eos'];labels=st['labels'];quota=fit['matched_quota'];entry={'captured_teacher':cap['summary'],'matched_per_arm':quota['total_per_arm'],'quota':quota['quota'],'arms':{}}
 captured={r['key']:r for cell in ('00','01','10','11') for r in cap['capture_'+cell]['rows']}
 base={r['key']:r for r in fit['repeat']['rows']}
 for arm in ('repeat','question','object','crossed'):
  v=fit[arm];assert v['exact_restore'] and v['nonW_exact'] and len(v['selected'])==quota['total_per_arm']
  by=collections.Counter()
  for r in v['selected']:
   src=captured[r['key']];step=src['steps'][r['pos']];assert step['event'] and step['feature']['sha']==r['feature_sha'] and step['target']==r['target']
   slot=(r['family'],r['pos'],r['target'],src['target'] if r['pos']==1 else None)
   by[str(slot)]+=1
  assert dict(by)==quota['quota']
  e={'unique_selected_rows':v['unique_selected_rows'],'support':v['support'],'fit_sha':v['fit_sha'],'test':{}}
  for split in ('train','heldout'):
   c=collections.Counter();g=collections.defaultdict(list);m=[]
   for r in v['rows']:
    if r['split']!=split:continue
    exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
    first=bool(r['committed_ids'] and r['committed_ids'][0]==r['target']);assert first==r['first_correct']
    o=r['observations'][0]
    c.update({'n':1,'exact':int(exact),'first_correct':int(first),'first_eventful':int(o['event']),'learned_eos':int(r['finish']=='learned_eos'),'no_mesh':int(r['finish']=='no_mesh_event'),'premature_eos':int(r['committed_ids']==[eos]),'gains_vs_repeat':int(exact and not base[r['key']]['exact_eos']),'losses_vs_repeat':int(not exact and base[r['key']]['exact_eos'])})
    if o['event']:
     t=labels.index(r['target']);m.append(o['scores'][t]-max(s for i,s in enumerate(o['scores']) if i!=t))
    g[r['scene']].append(r)
    assert r['budget']['accounting_valid'] and r['budget']['live_uncompressed_payload_bytes']==0
   for scene in g.values():
    assert len(scene)==4
    c['scenes']+=1;c['all4']+=all(r['exact_eos'] for r in scene)
   tot[(arm,split)].update(c);margins[(arm,split)].extend(m)
   e['test'][split]={'counts':dict(c),'median_target_margin':statistics.median(m) if m else None}
  entry['arms'][arm]=e
 out['seeds'][str(seed)]=entry
for (a,s),v in tot.items():out['aggregate'].setdefault(a,{})[s]={'counts':dict(v),'median_target_margin':statistics.median(margins[a,s]) if margins[a,s] else None}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
