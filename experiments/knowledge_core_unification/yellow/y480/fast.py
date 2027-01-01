import json,time,sys,gc,dataclasses,argparse
from pathlib import Path
import numpy as np,torch
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y480.reduce import reduce,verify
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y480.actual import unpack,audit
from ziwago.organism.trainer_handoff import data_sha256

parser=argparse.ArgumentParser();parser.add_argument('archives',type=Path,nargs='+');parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();torch.set_num_threads(1);out=[];paths=args.archives
for p in paths:
 a=json.load(open(p));m=torch.load(p.with_suffix('.BC_local.pt'),weights_only=False,map_location='cpu');W=m['B'];assert data_sha256(W)==a['B_projector_sha'];cap=a['C_stock_cap'];del m;gc.collect()
 arch={r['x']['sha']:unpack(r['x']) for k,v in a['fit'].items() if k in ('A_initial','B_committed','C_prior') or k.startswith('C_repair') for r in v['rows']};pan=a['solves'][-1]['post_candidate_panel'];X=np.stack([arch[r['read_sha']] for r in pan['rows']]);y=np.array([r['target'] for r in pan['rows']]);pins={(r['source'],r['wording']):r['source_pin'] for r in a['manifest']};lineage=tuple(json.dumps(dict(r,source_pin=pins[(r['source'],r['wording'])]),sort_keys=True) for r in pan['rows']);
 for mult in [1]+([4] if a['seed'] in (27593,27641,27901) else []):
  # mult>1 is repeated actual constraints for scale stress, not new physical observations.
  xx=np.tile(X,(mult,1));yy=np.tile(y,mult);ll=tuple(f'{r}#repeat{j}' for j in range(mult) for r in lineage);times0=[];times1=[];prep=[]
  for rep in range(3):
   t=time.perf_counter();b=solve(W.numpy(),xx,yy,cap=cap,qualified=True,audit_mode='cached');times0.append(time.perf_counter()-t);assert b.status=='fit_only_candidate'
   t=time.perf_counter();red=reduce(W.numpy(),xx,yy,lineage=ll,cap=cap,mode='duplicates');assert verify(W.numpy(),xx,yy,red,lineage=ll,cap=cap);prep.append(time.perf_counter()-t);idx=list(red.kept)
   t=time.perf_counter();r=solve(W.numpy(),xx[idx],yy[idx],cap=cap,qualified=True,audit_mode='cached');times1.append(time.perf_counter()-t);assert r.status=='fit_only_candidate'
  mm,sh=audit(W,xx,yy,r); assert min(mm)>=.02
  info=dict(seed=a['seed'],multiplicity=mult,scope='actual_earned' if mult==1 else 'synthetic_multiplicity_of_actual_rows',rows=len(xx),remaining=len(idx),removed=len(xx)-len(idx),prep=prep,baseline=times0,reduced=times1,speedup=float(np.median(times0)/np.median(np.array(prep)+times1)),solver_only_speedup=float(np.median(times0)/np.median(times1)),baseline_norm=b.norm,reduced_norm=r.norm,full_original_margin=float(min(mm)),full_audit_sha=sh,reduction=dataclasses.asdict(red));out.append(info);print(a['seed'],mult,len(xx),'->',len(idx),'speed',round(info['speedup'],2),'prep',round(np.median(prep),4),'norm',r.norm,flush=True);args.out.write_text(json.dumps(out,indent=2));del xx,yy,b,r;gc.collect()
 del W;gc.collect()
