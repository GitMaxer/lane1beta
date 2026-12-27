"""Recompute heldout actual free scores for matched-credit covariance fits."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);margins=collections.defaultdict(list);assocs=collections.defaultdict(list)
for seed in (173,191):
 d=read(root/f'seed{seed}.jsonl.gz');st=d['start'];assert d['summary']['status']=='completed'
 assert d['baseline']['fit_sha']==st['prior_crossed_fit']
 labels=st['labels'];eos=st['eos'];famlabels={'A':labels[:2],'B':labels[2:4]}
 base={r['key']:r for r in d['baseline']['rows']}
 rec={'start':{k:v for k,v in st.items() if k!='rows'},'arms':{}}
 for arm in ('baseline','isotropic','target_nuisance','contrast_alignment'):
  v=d[arm];assert v['exact_restore'] and v['nonW_exact'];er={}
  for split in ('train','heldout'):
   c=collections.Counter();g=collections.defaultdict(dict);m=[];asc=[]
   for r in v['rows']:
    if r['split']!=split:continue
    exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
    o=r['observations'][0];ref=base[r['key']]['observations'][0]
    c.update({'n':1,'exact':int(exact),'first':int(r['first_correct']),'first_eventful':int(o['event']),'no_mesh':int(r['finish']=='no_mesh_event'),'premature_EOS':int(r['committed_ids']==[eos]),'learned_EOS':int(r['finish']=='learned_eos'),'first_feature_equal_baseline':int(o['feature']['sha']==ref['feature']['sha']),'gains':int(exact and not base[r['key']]['exact_eos']),'losses':int(not exact and base[r['key']]['exact_eos'])})
    g[r['scene']][r['swap'],r['referent']]=r
    if o['event']:
     t=labels.index(r['target']);m.append(o['scores'][t]-max(s for i,s in enumerate(o['scores']) if i!=t))
   for name,b in g.items():
    rs=list(b.values());assert len(rs)==4;c['scenes']+=1;c['all4']+=all(r['exact_eos'] for r in rs);f=rs[0]['family']
    if all(r['observations'][0]['event'] for r in rs):
     l0,l1=map(labels.index,famlabels[f])
     def delta(s,q):
      score=b[s,q]['observations'][0]['scores'];return score[l0]-score[l1]
     z=[delta(0,0),-delta(0,1),-delta(1,0),delta(1,1)]
     asc.append(float(np.mean(z)));c['association_scenes']+=1;c['all4_positive_margin']+=all(i>0 for i in z)
   tot[arm,split].update(c);margins[arm,split].extend(m);assocs[arm,split].extend(asc);er[split]={'counts':dict(c),'median_target_margin':statistics.median(m) if m else None,'association_scene_mean_margins':asc}
  rec['arms'][arm]=er
 out['seeds'][str(seed)]=rec
for (a,s),v in tot.items():out['aggregate'].setdefault(a,{})[s]={'counts':dict(v),'median_target_margin':statistics.median(margins[a,s]) if margins[a,s] else None,'median_signed_association_contrast_margin':statistics.median(assocs[a,s]) if assocs[a,s] else None}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
