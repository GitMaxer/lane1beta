import json
from pathlib import Path
import numpy as np
rng=np.random.default_rng(2027010265)
out={}
for f in ['result.json','scale.json']:
 x=json.load(open(f));rows=x['rows'];o={};out[f]=o
 o['runs']=len(rows);o['measurements']=sum(2*len(r['observations']) for r in rows);o['pad']=sum(v['pair'] is None for r in rows for v in r['observations']);o['complete']=sum(r['evaluation']['complete'] for r in rows)
 o['metrics']={}
 for mode in ['clean','independent','common','stale_marked','stale_silent','aliased']:
  for p,ad in [(p,v) for p in ['extension','plex2','quasi80','topology'] for v in [True,False]]+[('random',False)]:
   r=[r for r in rows if r['mode']==mode and r['policy']==p and r['adaptive']==ad]
   o['metrics'][f'{mode}/{p}/{ad}']={'mean':{k:float(np.mean([z['evaluation'][k] for z in r])) for k in ['size','utility','used_overlay_pairs']},'counts':{k:sum(z['evaluation'][k] for z in r) for k in ['bad','false_attestations','positive','negative','complete']},'search_work_mean':{k:float(np.mean([z['work'][k] for z in r])) for k in r[0]['work']},'final_search_mean':{k:float(np.mean([z['final'][k] for z in r])) for k in ['states','pairs','preprocessing_pairs']},'refusals':{k:sum(v['status']==k for z in r for v in z['observations']) for k in ['stale','aliased','absent','disagree','agreed']}}
 o['paired']={}
 for mode in ['clean','independent','common','stale_silent']:
  d={(z['kind'],z['world'],z['policy'],z['adaptive']):z['evaluation']['utility'] for z in rows if z['mode']==mode};keys=sorted(set((a,b) for a,b,_,_ in d))
  for p,ad,q,bd in [('quasi80',True,'extension',True),('quasi80',True,'topology',True),('plex2',True,'extension',True),('topology',True,'topology',False),('extension',True,'extension',False),('quasi80',True,'quasi80',False)]:
   y=np.array([d[(a,b,p,ad)]-d[(a,b,q,bd)] for a,b in keys]);bs=y[rng.integers(len(y),size=(10000,len(y)))].mean(1)
   o['paired'][f'{mode}/{p}/{ad}/{q}/{bd}']=dict(mean=float(y.mean()),ci=np.quantile(bs,[.025,.975]).tolist(),wins=int(sum(y>0)),losses=int(sum(y<0)),ties=int(sum(y==0)))
Path('analysis.json').write_text(json.dumps(out,indent=2))
