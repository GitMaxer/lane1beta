"""Recompute factorial scene metrics and target contrast from raw native evidence."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
def measure(rs,eos):
 counts=collections.Counter();scenes=collections.defaultdict(list)
 for r in rs:
  exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
  counts.update({'n':1,'exact':int(exact),'first':int(bool(r['committed_ids'] and r['committed_ids'][0]==r['target'])),'premature_eos':int(r['committed_ids']==[eos]),'learned_eos':int(r['finish']=='learned_eos'),'no_mesh':int(r['finish']=='no_mesh_event'),'token_budget':int(r['finish']=='token_budget')})
  scenes[r['scene']].append(r)
 for scene in scenes.values():
  assert len(scene)==4
  counts['scenes']+=1;counts['all4']+=all(r['exact_eos'] for r in scene)
  counts['assignment_pairs']+=2;counts['assignment_both']+=sum(all(r['exact_eos'] for r in scene if r['referent']==ref) for ref in (0,1))
  counts['referent_pairs']+=2;counts['referent_both']+=sum(all(r['exact_eos'] for r in scene if r['swap']==sw) for sw in (0,1))
 return counts
def capture_metrics(rows):
 counts=collections.Counter();groups=collections.defaultdict(list);scenes=collections.defaultdict(list);ds={}
 for r in rows:
  steps=r['steps'];counts['n']+=1;counts['first_eventful']+=steps[0]['event'];counts['teacher_eos_eventful']+=steps[1]['event']
  if steps[0]['event']:groups[steps[0]['feature']['sha']].append(r['target'])
  scenes[r['scene']].append(r)
 counts['exact_feature_ceiling']=sum(max(collections.Counter(v).values()) for v in groups.values())
 detail={}
 for k,v in scenes.items():
  b={(r['swap'],r['referent']):r for r in v};assert len(b)==4
  get=lambda s,r:b[s,r]['steps'][0]['feature'];q=lambda s,r:b[s,r]['query']
  pairs={'assignment':[((0,0),(1,0)),((0,1),(1,1))],'referent':[((0,0),(0,1)),((1,0),(1,1))]}
  for kind,ps in pairs.items():
   for x,y in ps:
    assert b[x]['target']!=b[y]['target']
    counts[kind+'_pairs']+=1;both=b[x]['steps'][0]['event'] and b[y]['steps'][0]['event']
    counts[kind+'_both_eventful']+=both;counts[kind+'_feature_aliases']+=both and get(*x)['sha']==get(*y)['sha'];counts[kind+'_query_aliases']+=q(*x)['sha']==q(*y)['sha']
  n=len({get(*x)['sha'] for x in b});counts['scenes']+=1;counts['scenes_four_distinct_features']+=n==4;counts['scenes_one_feature']+=n==1
  all_events=all(r['steps'][0]['event'] for r in v)
  d=(np.array(get(0,0)['values'])+np.array(get(1,1)['values'])-np.array(get(0,1)['values'])-np.array(get(1,0)['values']))*.5
  norm=float(np.linalg.norm(d));detail[k]={'feature_distinct':n,'all_eventful':all_events,'target_contrast_l2':norm,'target_contrast_zero':norm==0}
  counts['scenes_zero_interaction']+=norm==0 and all_events
  if all_events:ds[k]=d
 return counts,detail,ds
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);caps=collections.defaultdict(collections.Counter);cosines=collections.defaultdict(list);norms=collections.defaultdict(list);budget_peaks={}
for seed in (131,149):
 entry={};anchor=None
 for mode in ('native','consistent'):
  d=read(root/f'{mode}-seed{seed}.jsonl.gz')
  st=d['start'];assert d['summary']['status']=='completed';assert d['free']['exact_restore'] and d['free']['nonW_exact']
  x=(st['initial_sha'],st['initial_nonW_sha'],st['initial_W_sha'],st['rows'])
  if anchor is None:anchor=x
  else:assert x==anchor
  rec={'initial_sha':st['initial_sha'],'W_sha':st['initial_W_sha'],'capture':{},'free':{},'contrast':{}}
  dv={}
  for split,stage in [('train','train_capture'),('heldout','heldout_readonly_capture')]:
   assert d[stage]['anchor_exact']
   met,z,ds=capture_metrics(d[stage]['rows']);rec['capture'][split]=dict(met);caps[(mode,split)].update(met);rec['contrast'].update(z);dv.update(ds)
   norms[(mode,split)].extend(s['target_contrast_l2'] for s in z.values() if s['all_eventful'])
   rows=[r for r in d['free']['rows'] if r['split']==split]
   c=measure(rows,st['eos']);assert c['exact']==d['free']['aggregate'][split]['exact_eos'];rec['free'][split]=dict(c);tot[(mode,split)].update(c)
  for fam in ('A','B'):
   tr=[v for k,v in dv.items() if k.startswith(fam+'-train')]
   mean=np.mean(tr,axis=0) if tr else None
   for k,v in dv.items():
    if not k.startswith(fam+'-heldout'):continue
    norm=float(np.linalg.norm(v));dn=float(np.linalg.norm(mean)) if mean is not None else 0
    cos=float(v@mean/(norm*dn)) if norm>0 and dn>0 else None
    rec['contrast'][k]['cosine_to_mean_train_family_contrast']=cos
    if cos is not None:cosines[mode].append(cos)
  assert all(r['budget']['accounting_valid'] and r['budget']['live_uncompressed_payload_bytes']==0 for r in d['free']['rows'])
  rec['budget_peak_bytes']=max(r['budget']['peak_reserved_payload_bytes'] for r in d['free']['rows'])
  rec['free_median_wall_s']=statistics.median(r['wall_s'] for r in d['free']['rows'])
  entry[mode]=rec
 out['seeds'][str(seed)]=entry
for (m,s),v in tot.items():out['aggregate'].setdefault(m,{}).setdefault('free',{})[s]=dict(v)
for (m,s),v in caps.items():out['aggregate'].setdefault(m,{}).setdefault('capture',{})[s]=dict(v)
for (m,s),v in norms.items():out['aggregate'][m].setdefault('interaction_l2',{})[s]={'n':len(v),'min':min(v),'median':statistics.median(v),'max':max(v)}
for m,vs in cosines.items():out['aggregate'][m]['heldout_contrast_cosine_to_train_family']={'n':len(vs),'values':vs,'median':statistics.median(vs)}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
