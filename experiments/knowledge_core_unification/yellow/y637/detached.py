"""Detached prior Y630 actual FIT-only replay sanity; never native/model reuse."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta
from ziwago.organism.trainer_handoff import data_sha256

def run(path):
 x=json.loads(path.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,A=p['W0'],p['A'];assert x['seed']==28487 and data_sha256(W0)==x['W0_sha'] and data_sha256(A)==x['A_sha'];ev=x['observations'];assert len(ev)==6 and sum(z['corrective'] and z['position']==1 for z in ev)==1 and sum(z['corrective_eos'] for z in ev)==1;cap=norm_delta(A,W0);assert cap==x['stock_cap'];X=np.stack([unpack(z['x']).reshape(-1) for z in ev]);Y=np.asarray([z['target'] for z in ev],dtype='i8');s=solve(W0.numpy(),X,Y,cap=cap,qualified=True,margin=.02,audit_mode='cached',seed=x['seed']+1);assert s.status=='fit_only_candidate';C=W0.clone();C[:,list(s.columns)]=torch.from_numpy(s.candidate.copy());assert data_sha256(C)==x['seal']['C_sha'];mm=[]
 for r,y in zip(X,Y,strict=True):
  sc=torch.from_numpy(r.copy())@C;own=float(sc[y]);sc[y]=-torch.inf;mm.append(own-float(sc.max()))
 assert min(mm)>=.02 and norm_delta(C,W0)<=cap+1e-8
 return dict(scope='detached prior Y630 FIT-only final C parity; no prior held, no native/model reuse',prior_seed=x['seed'],prior_W0_sha=x['W0_sha'],prior_A_sha=x['A_sha'],prior_C_sha=data_sha256(C),actual_rows=len(ev),stock_cap=cap,represented_norm=norm_delta(C,W0),independent_min_margin=min(mm),column_count=len(s.columns))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.archive);a.out.write_text(json.dumps(r,indent=2));print(r)
