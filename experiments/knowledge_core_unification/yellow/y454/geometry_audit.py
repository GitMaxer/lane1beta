"""Post-seal diagnostic of FIT→held transfer. Never used to choose candidate."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y450.protect import basis
from ziwago.organism.trainer_handoff import data_sha256
from .audit import unpack

def audit(doc,A,D):
 assert doc['seal']['fit_only'] and doc['seal']['direct_sha']==data_sha256(D) and doc['A_sha']==data_sha256(A)
 fit=doc['fit']['direct_content'];held=doc['arms']['direct_margin'];X=np.stack([unpack(r['x']) for r in doc['fit']['A_projector_old']['rows'] if r['event'] and r['native_eventful']]);U,_=basis(X);pair={}
 for c in doc['cases']:
  a=next(r for r in fit['rows'] if r['id']==c['id'] and r['position']==0);b=next(r for r in held['rows'] if r['id']==c['id'] and r['position']==0);x=torch.from_numpy(unpack(a['x']).copy());y=torch.from_numpy(unpack(b['x']).copy());z=x.double()-U@(U.T@x.double());g=float(y.double()@z/(z@z)) if float(z.norm())>1e-10 else None
  for r,v in ((a,x),(b,y)):assert data_sha256(v@D)==r['scores_sha']
  target=doc['direct_steps'][0]['target']
  def margin(M,v):
   s=v@M;o=s.clone();o[target]=-torch.inf;return dict(margin=float(s[target]-o.max()),target_score=float(s[target]),competitor=int(o.argmax()),competitor_score=float(o.max()))
  pair[c['phase']]=dict(source=c['id'],fit_held_l2=float((x-y).norm()),cosine=float(x@y/(x.norm()*y.norm())),same_feature=torch.equal(x,y),protected_residual_norm=float(z.norm()),fit_to_held_overlap=g,actual_D_fit_target_margin=margin(D,x),actual_D_held_target_margin=margin(D,y),A_held_target_margin=margin(A,y))
 return dict(seed=doc['seed'],postseal=True,source_pairs=pair)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--ab',type=Path,required=True);p.add_argument('--direct',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);AB=torch.load(a.ab,weights_only=False,map_location='cpu');D=torch.load(a.direct,weights_only=False,map_location='cpu');a.out.write_text(json.dumps(audit(json.loads(a.input.read_text()),AB['A'],D['D']),indent=2,allow_nan=False)+'\n')
