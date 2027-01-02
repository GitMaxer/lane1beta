import json,sys
from pathlib import Path
import numpy as np
from summarize import dist
d=[json.loads(Path(p).read_text()) for p in sys.argv[1:3]]
rows=sum([r['rows'] for r in d],[]);idx={(r['seed'],r['source'],r['history'],r['arm']):r for r in rows}
assert len(idx)==len(rows)
keys={k[:-1] for k in idx};out=dict(rows=len(rows),physical_ticks=sum(r['physical_ticks'] for r in d),history_ticks=sum(r['warm']*len(r['rows']) for r in d),query_ticks=2*len(rows))
for k in keys:
 a,b,c=[idx[k+(x,)] for x in ('consistent','gated','fixed')]
 assert a['start']==b['start']==c['start'] and a['pre_ctx']==b['pre_ctx']==c['pre_ctx'] and a['bank']==b['bank']==c['bank'] and a['selected']==b['selected']==c['selected']
 assert a['receipts'][:-2]==b['receipts'][:-2]==c['receipts'][:-2]
 assert a['detail']['stock']==b['detail']['stock']==c['detail']['stock']
out['matched_histories']=len(keys)
for hist in ('repeat','alternate'):
 v=[idx[k+('gated',)]['start']['ach'] for k in keys if k[2]==hist];out[hist+'_ach']=[min(v),max(v)]
for arm in ('gated','fixed'):
 for other in (('consistent',) if arm=='fixed' else ('consistent','fixed')):
  p=[(idx[k+(arm,)],idx[k+(other,)]) for k in keys];distances=[dist(a['query'],b['query']) for a,b in p]
  out[arm+'_vs_'+other]=dict(count=len(p),changed_query=sum(x>1e-8 for x in distances),min_q_distance=min(distances),max_q_distance=max(distances),mean_q_distance=float(np.mean(distances)),physical_exact={key:sum(a['frames'][t]['sha'][key]==b['frames'][t]['sha'][key] for a,b in p for t in (0,1)) for key in p[0][0]['frames'][0]['sha']})
for arm in ('consistent','gated','fixed'):
 p=[(idx[(seed,src,'repeat',arm)],idx[(seed,src,'alternate',arm)]) for seed,src in {(k[0],k[1]) for k in keys}]
 dists=[dist(a['query'],b['query']) for a,b in p];delta=[b['start']['ach']-a['start']['ach'] for a,b in p]
 out[arm+'_history']=dict(count=len(p),changed_query=sum(x>1e-8 for x in dists),q_dist_min=min(dists),q_dist_max=max(dists),mean_q_dist=float(np.mean(dists)),ach_delta_min=min(delta),ach_delta_max=max(delta),same_selected=sum(a['selected']==b['selected'] for a,b in p),physical_exact={key:sum(a['frames'][t]['sha'][key]==b['frames'][t]['sha'][key] for a,b in p for t in (0,1)) for key in p[0][0]['frames'][0]['sha']})
Path(sys.argv[3]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
