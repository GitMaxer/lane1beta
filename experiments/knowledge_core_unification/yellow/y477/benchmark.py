import json,time,sys
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y477.actual import unpack
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve as local
from experiments.knowledge_core_unification.yellow.y468.margin_solver import solve as global_solve

torch.set_num_threads(1);out=[]
for seed in [27593,27683]:
 p=Path('../y472')/f'actual_{seed}.json';a=json.load(open(p));W=torch.load(p.with_suffix('.BC_local.pt'),weights_only=False,map_location='cpu')['B'].numpy();cap=a['C_stock_cap'];archive={r['x']['sha']:unpack(r['x']) for k,v in a['fit'].items() if k in ('B_committed','C_prior','C_repair0') for r in v['rows']}
 for tag,pan in [('initial',a['panel']),('earned',a['solves'][0]['post_candidate_panel'])]:
  X=np.stack([archive[r['read_sha']] for r in pan['rows']]);y=[r['target'] for r in pan['rows']];earned=[r['earned_eos'] for r in pan['rows']];t=[];g=[]
  for repeat in range(3):
   t0=time.perf_counter();r=global_solve(W,np.empty((0,W.shape[0]),dtype='f8'),X,y,eos_id=50256,eventful=[True]*len(y),earned_eos=earned,cap=cap,scope='fit_only');g.append(time.perf_counter()-t0);assert r.status=='fit_only_candidate'
   t0=time.perf_counter();l=local(W,X,y,cap=cap,qualified=True);t.append(time.perf_counter()-t0);assert l.status=='fit_only_candidate'
  info=dict(seed=seed,panel=tag,rows=len(X),global_seconds=g,local_seconds=t,median_speedup=float(np.median(g)/np.median(t)),global_norm=r.represented_norm,local_norm=l.norm,local_columns=len(l.columns),global_columns=len(r.columns));out.append(info);print(info,flush=True)
 Path('benchmark.json').write_text(json.dumps(out,indent=2))
