"""Recompute native crossed novelty scores and within-scene contrasts."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
def stats(v):return {'n':len(v),'min':min(v),'median':statistics.median(v),'max':max(v)} if v else {'n':0}
def cosine(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den) if den else None
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);margins=collections.defaultdict(list);eos_margins=collections.defaultdict(list);contrasts=collections.defaultdict(list);query_l2=collections.defaultdict(list);feature_l2=collections.defaultdict(list);scene_cos=collections.defaultdict(list)
for seed in (131,149):
 d=read(root/f'seed{seed}.jsonl.gz');assert d['summary']['status']=='completed'
 st=d['start'];assert st['exact_restored_prior_W_owner'];eos=st['eos'];labels=st['labels'];ei=labels.index(eos)
 base={ (r['scene'],r['swap'],r['referent']):r for r in d['cell_00']['rows']}
 base_scene=collections.defaultdict(dict)
 for k,r in base.items():base_scene[k[0]][k[1:]]=r
 def target_contrast(b):
  z=lambda s,q:np.array(b[s,q]['observations'][0]['feature']['values'])
  return .5*(z(0,0)+z(1,1)-z(0,1)-z(1,0))
 refcontrast={scene:target_contrast(b) for scene,b in base_scene.items()}
 entry={'fit_sha':st['prior_fit_sha'],'cells':{}}
 for cell in ('00','01','10','11'):
  s=d['cell_'+cell];assert s['exact_restore'] and s['nonW_exact'] and s['fit_sha']==st['prior_fit_sha']
  counts=collections.Counter();scenes=collections.defaultdict(dict);ms=[];em=[];qds=[];fds=[]
  for r in s['rows']:
   exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
   first=bool(r['committed_ids'] and r['committed_ids'][0]==r['target']);assert first==r['first_correct']
   assert r['budget']['accounting_valid'] and r['budget']['live_uncompressed_payload_bytes']==0
   obs=r['observations'];o=obs[0];assert o['pos']==0
   counts.update({'n':1,'exact':int(exact),'first_correct':int(first),'first_eventful':int(o['event']),'premature_eos':int(r['committed_ids']==[eos]),'learned_eos':int(r['finish']=='learned_eos'),'no_mesh':int(r['finish']=='no_mesh_event'),'no_mesh_at_first':int(r['finish']=='no_mesh_event' and not r['committed_ids']),'no_mesh_after_first':int(r['finish']=='no_mesh_event' and bool(r['committed_ids'])),'correct_first_no_mesh':int(first and r['finish']=='no_mesh_event'),'token_budget':int(r['finish']=='token_budget')})
   if o['event']:
    scores=o['scores'];t=labels.index(r['target'])
    ms.append(float(scores[t]-max(v for i,v in enumerate(scores) if i!=t)))
    em.append(float(scores[ei]-max(v for i,v in enumerate(scores) if i!=ei)))
    counts['native_argmax_matches_first']+=bool(r['committed_ids'] and r['committed_ids'][0]==labels[int(np.argmax(scores))])
   prev=base[r['scene'],r['swap'],r['referent']]['observations'][0]
   qds.append(float(np.linalg.norm(np.array(o['query']['values'])-prev['query']['values'])))
   fds.append(float(np.linalg.norm(np.array(o['feature']['values'])-prev['feature']['values'])))
   scenes[r['scene']][r['swap'],r['referent']]=r
  cs=[];ns=[]
  for name,b in scenes.items():
   assert len(b)==4;lst=list(b.values());counts['scenes']+=1;counts['all4']+=all(r['exact_eos'] for r in lst)
   counts['assignment_pairs']+=2;counts['assignment_both']+=sum(b[0,q]['exact_eos'] and b[1,q]['exact_eos'] for q in (0,1))
   counts['referent_pairs']+=2;counts['referent_both']+=sum(b[s,0]['exact_eos'] and b[s,1]['exact_eos'] for s in (0,1))
   if all(r['observations'][0]['event'] for r in lst):
    v=target_contrast(b);ns.append(float(np.linalg.norm(v)));co=cosine(v,refcontrast[name]);cs.extend([] if co is None else [co])
  entry['cells'][cell]={'counts':dict(counts),'target_margin':stats(ms),'EOS_over_content_margin':stats(em),'contrast_norm':stats(ns),'contrast_cosine_to_same_scene_baseline':stats(cs),'query_l2_to_same_cell_baseline':stats(qds),'feature_l2_to_same_cell_baseline':stats(fds)}
  tot[cell].update(counts);margins[cell].extend(ms);eos_margins[cell].extend(em);contrasts[cell].extend(ns);scene_cos[cell].extend(cs);query_l2[cell].extend(qds);feature_l2[cell].extend(fds)
 out['seeds'][str(seed)]=entry
for cell,c in tot.items():
 out['aggregate'][cell]={'counts':dict(c),'target_margin':stats(margins[cell]),'EOS_over_content_margin':stats(eos_margins[cell]),'contrast_norm':stats(contrasts[cell]),'contrast_cosine_to_same_scene_baseline':stats(scene_cos[cell]),'query_l2_to_same_cell_baseline':stats(query_l2[cell]),'feature_l2_to_same_cell_baseline':stats(feature_l2[cell])}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
