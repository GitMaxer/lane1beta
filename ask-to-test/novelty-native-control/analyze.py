"""Compare identical novelty factorial under exact prior native versus
consistent W and owner; actual free score and feature alias measurements."""
import gzip,json,collections,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);margins=collections.defaultdict(list);assocs=collections.defaultdict(list);cos=collections.defaultdict(list)
for seed in (131,149):
 entry={};refrows=None
 for mode in ('native','consistent'):
  p=root/f'seed{seed}.jsonl.gz' if mode=='native' else root.parent/'novelty-factor'/f'seed{seed}.jsonl.gz'
  d=read(p);st=d['start'];assert d['summary']['status']=='completed' and st['exact_restored_prior_W_owner']
  if refrows is None:refrows=st['rows']
  else:assert refrows==st['rows']
  labels=st['labels'];eos=st['eos'];famlabels={'A':labels[:2],'B':labels[2:4]}
  er={'fit_sha':st['prior_fit_sha'],'cells':{}}
  for cell in ('00','01','10','11'):
   s=d['cell_'+cell];assert s['exact_restore'] and s['nonW_exact']
   cnt=collections.Counter();g=collections.defaultdict(dict);m=[];asc=[]
   for r in s['rows']:
    exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
    o=r['observations'][0];f=r['family']
    cnt.update({'n':1,'exact':int(exact),'first':int(r['first_correct']),'first_eventful':int(o['event']),'no_mesh':int(r['finish']=='no_mesh_event'),'premature_EOS':int(r['committed_ids']==[eos]),'learned_EOS':int(r['finish']=='learned_eos')})
    g[r['scene']][r['swap'],r['referent']]=r
    if o['event']:
     t=labels.index(r['target']);m.append(o['scores'][t]-max(v for i,v in enumerate(o['scores']) if i!=t))
   for name,b in g.items():
    rs=list(b.values());assert len(rs)==4;cnt['scenes']+=1;cnt['all4']+=all(r['exact_eos'] for r in rs);f=rs[0]['family']
    for kind,ps in [('assignment',[((0,0),(1,0)),((0,1),(1,1))]),('referent',[((0,0),(0,1)),((1,0),(1,1))])]:
     for x,y in ps:
      u,v=b[x],b[y];assert u['target']!=v['target'];ou,ov=u['observations'][0],v['observations'][0]
      cnt[kind+'_pairs']+=1;both=ou['event'] and ov['event'];cnt[kind+'_both_eventful']+=both;cnt[kind+'_query_aliases']+=ou['query']['sha']==ov['query']['sha'];cnt[kind+'_feature_aliases']+=both and ou['feature']['sha']==ov['feature']['sha'];cnt[kind+'_both_exact']+=u['exact_eos'] and v['exact_eos']
    if all(r['observations'][0]['event'] for r in rs):
     l0,l1=map(labels.index,famlabels[f])
     def gmargin(s,q):
      scores=b[s,q]['observations'][0]['scores'];return scores[l0]-scores[l1]
     v=[gmargin(0,0),-gmargin(0,1),-gmargin(1,0),gmargin(1,1)]
     asc.append(max(-1e9,min(1e9,float(np.mean(v)))))
     cnt['all4_positive_association_margin']+=all(x>0 for x in v)
     cnt['association_scenes']+=1
   tot[(mode,cell)].update(cnt);margins[(mode,cell)].extend(m);assocs[(mode,cell)].extend(asc);er['cells'][cell]={'counts':dict(cnt),'median_target_margin':statistics.median(m) if m else None,'association_scene_mean_margins':asc}
  entry[mode]=er
 out['seeds'][str(seed)]=entry
for (m,cell),v in tot.items():out['aggregate'].setdefault(m,{})[cell]={'counts':dict(v),'median_target_margin':statistics.median(margins[m,cell]) if margins[m,cell] else None,'median_signed_association_contrast_margin':statistics.median(assocs[m,cell]) if assocs[m,cell] else None}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
