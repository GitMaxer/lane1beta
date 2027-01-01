import json,sys,time
from pathlib import Path
import numpy as np,torch
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def main():
 torch.set_num_threads(1);out=[]
 for seed in [27593,27683]:
  p=Path('../y472')/f'actual_{seed}.json';a=json.load(open(p));m=torch.load(p.with_suffix('.BC_local.pt'),weights_only=False,map_location='cpu');W=m['B'];assert data_sha256(W)==a['B_projector_sha'];cap=a['C_stock_cap'];
  for tag,pan in [('initial',a['panel']),('earned',a['solves'][0]['post_candidate_panel'])]:
   archive={r['x']['sha']:unpack(r['x']) for k,v in a['fit'].items() if k in ('B_committed','C_prior','C_repair0') for r in v['rows']};X=np.stack([archive[r['read_sha']] for r in pan['rows']]);y=[r['target'] for r in pan['rows']]
   for order in ['forward','reverse','shuffled']:
    r=solve(W.numpy(),X,y,cap=cap,qualified=pan['status']!='refused',order=order,seed=seed);d={k:v for k,v in vars(r).items() if k!='candidate'};d.update(seed=seed,panel=tag,order=order,row_count=len(X),stock_cap=cap,initial_global_norm=a['solves'][0]['actual_norm']);
    if r.candidate is not None:
     D=W.clone();D[:,list(r.columns)]=torch.from_numpy(r.candidate.copy());scores=torch.stack([torch.from_numpy(row)@D for row in X]);tt=torch.tensor(y);own=scores[torch.arange(len(X)),tt].clone();scores[torch.arange(len(X)),tt]=-torch.inf;d['native_margin']=float((own-scores.max(1).values).min());d['native_sha']=data_sha256(D);d['native_match']=bool(d['native_margin']>=.02)
    out.append(d);print(seed,tag,order,d['status'],d['norm'],d['lower'],d['sweeps'],d['seconds'],flush=True)
   Path('actual.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
