"""No native computation: actual prior Y630 FIT-only W0 sanity, prospective gate."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta
from ziwago.organism.trainer_handoff import data_sha256
from .gate import classify

def run(path):
 x=json.loads(path.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,A=p['W0'],p['A'];assert data_sha256(W0)==x['W0_sha'] and data_sha256(A)==x['A_sha'];r=x['fit']['A'];target=x['target_ids'];cases=[dict(id=z['case_id']) for z in r['report']['rows']];g=classify(r['rows'],cases,target,r['report']['rows']);assert g['mode']=='fit_replacement_candidate' and len(g['protected_ids'])==1
 obs=[]
 for c in cases:
  rows=[z for z in r['rows'] if z['id']==c['id']]
  for z in rows:
   score=torch.from_numpy(unpack(z['x']).copy())@A;assert data_sha256(score)==z['scores_sha'] and int(score.argmax())==z['winner']
  obs.extend(qualified(rows,tuple(target))['observations'])
 X=np.stack([unpack(z['x']) for z in obs]);Y=np.asarray([z['target'] for z in obs],dtype='i8');cap=norm_delta(A,W0);s=solve(W0.numpy(),X,Y,cap=cap,qualified=True,margin=.02,audit_mode='cached',seed=x['seed']);assert s.status=='fit_only_candidate';C=W0.clone();C[:,list(s.columns)]=torch.from_numpy(s.candidate.copy());assert data_sha256(C)==x['rounds'][0]['candidate_sha'];mm=[]
 for xx,y in zip(X,Y,strict=True):
  score=torch.from_numpy(xx.copy())@C;own=float(score[y]);score[y]=-torch.inf;mm.append(own-float(score.max()))
 assert min(mm)>=.02 and norm_delta(C,W0)<=cap+1e-8
 return dict(scope='detached prior Y630 actual FIT-only reproduction, no held, no new owner/physiology',prior_seed=x['seed'],prior_candidate_sha=data_sha256(C),actual_rows=len(obs),protected_complete_count=len(g['protected_ids']),stock_cap=cap,represented_norm=norm_delta(C,W0),independent_min_margin=min(mm),prospective_gate=g['mode'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.archive);a.out.write_text(json.dumps(r,indent=2));print(r)
