"""Read-only comparison of actual observed native stock/anchor first reads at same B360 owner.
No W reconstruction or alternative physical trajectory assembled."""
import json,sys,math
from pathlib import Path
import numpy as np
rows=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
stock={r['case']:r['row']for r in rows if r['stage']=='free' and r['label']=='after_B360'}
alt={r['case']:r['row']for r in rows if r['stage']=='free' and r['label']=='route_anchor'}
assert len(stock)==len(alt)==16
group=[r for r in rows if r['stage']=='restore' and r['label'] in ('after_B360','route_anchor')]
assert len(group)==2 and group[0]['owner']==group[1]['owner'] and all(r['exact']for r in group)
out=[]
for k in stock:
 a,b=stock[k],alt[k];pa,pb=a['distributions'][0],b['distributions'][0]
 x=np.array(pa['read']['values'],dtype=np.float64);y=np.array(pb['read']['values'],dtype=np.float64)
 d=y-x;ss=float(d@d)
 out.append({'case':k,'stock_exact':a['exact_eos'],'anchor_exact':b['exact_eos'],'stock_available':pa['eventful'],'anchor_available':pb['eventful'],'stock_margin':a['full_rank'][0]['margin'],'anchor_margin':b['full_rank'][0]['margin'],'native_read_hash_equal':pa['read']['sha']==pb['read']['sha'],'native_full_score_hash_equal':pa['score_sha']==pb['score_sha'],'read_l2':math.sqrt(ss),'read_cos':float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y))) if np.linalg.norm(x)*np.linalg.norm(y)>0 else None,'block_fraction':{k:float(d[i:j]@d[i:j])/ss if ss else 0 for k,i,j in [('afferent',0,64),('history',64,128),('binding',128,384),('population',384,512),('rate',512,516)]}})
print(json.dumps(out,indent=2))
