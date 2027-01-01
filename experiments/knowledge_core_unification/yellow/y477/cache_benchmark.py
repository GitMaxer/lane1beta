import json,time
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y477.actual import unpack
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve

torch.set_num_threads(1);out=[]
for seed in [27593,27683]:
 p=Path('../y472')/f'actual_{seed}.json';a=json.load(open(p));W=torch.load(p.with_suffix('.BC_local.pt'),weights_only=False,map_location='cpu')['B'].numpy();cap=a['C_stock_cap'];archive={r['x']['sha']:unpack(r['x']) for k,v in a['fit'].items() if k in ('B_committed','C_prior','C_repair0') for r in v['rows']}
 for tag,pan in [('initial',a['panel']),('earned',a['solves'][0]['post_candidate_panel'])]:
  X=np.stack([archive[r['read_sha']] for r in pan['rows']]);y=[r['target'] for r in pan['rows']];ds=[];cs=[]
  for order in ['forward','reverse','shuffled']:
   for repeat in range(3):
    d=solve(W,X,y,cap=cap,qualified=True,order=order,seed=seed);c=solve(W,X,y,cap=cap,qualified=True,order=order,seed=seed,audit_mode='cached');assert d.status==c.status=='fit_only_candidate' and d.columns==c.columns and np.array_equal(d.candidate,c.candidate) and d.lower==c.lower and d.updates==c.updates;ds.append(d.seconds);cs.append(c.seconds)
  info=dict(seed=seed,panel=tag,rows=len(X),bitwise=9,dense=ds,cached=cs,speedup=float(np.median(ds)/np.median(cs)));out.append(info);print(info,flush=True)
 Path('cache_benchmark.json').write_text(json.dumps(out,indent=2))
