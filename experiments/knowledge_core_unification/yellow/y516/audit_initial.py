"""Independent fresh A/B training receipts and FIT-only initial D seal audit."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y459.evaluate import materialize
from ziwago.organism.trainer_handoff import data_sha256

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);cr=a.capture.read_bytes();er=a.eval.read_bytes();c=json.loads(cr);e=json.loads(er);seed=c['seed'];assert seed in (28161,28163,28167) and e['seed']==seed and not e.get('held');m=torch.load(a.capture.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B,P=m['A'],m['B'],m['P'];assert data_sha256(A)==c['A_sha'] and data_sha256(B)==c['B_sha'];out=dict(seed=seed,capture_sha=sha256(cr).hexdigest(),eval_sha=sha256(er).hexdigest(),training_ticks=sum(z['ticks'] for z in c['training']),fit_ticks=0,score_rows=0,initial_D_admitted=False,checks=[])
 def rows(d,W,name):
  assert d['fit'];out['fit_ticks']+=d['report']['physical_ticks'];out['score_rows']+=len(d['rows']);
  for r in d['rows']:
   x=torch.from_numpy(unpack(r['x']).copy());z=x@W;assert data_sha256(z)==r['scores_sha'] and int(z.argmax())==r['winner']
  out['checks'].append(dict(name=name,rows=len(d['rows']),ticks=d['report']['physical_ticks']))
 rows(c['A_fit'],A,'A_fit');rows(c['fit']['B_stock'],B,'B_stock');rows(c['fit']['A_projector'],A,'A_projector')
 if P is not None:assert data_sha256(P)==c['P_sha'];rows(c['fit']['protected_P'],P,'protected_P')
 if c['status']=='ready_fit_solver':
  X=np.stack([unpack(r['x']) for r in c['old_rows']]);D=None
  for i,s in enumerate(e['solves']):
   z=s['rows'];Z=np.stack([unpack(r['x']) for r in z]);D,info=materialize(A,B,X,Z,[r['target'] for r in z],[r['eventful'] for r in z],[r['earned_eos'] for r in z]);assert info['status']==s['status'] and info['reason']==s['reason']
   if D is None:break
   assert info['candidate_sha']==s['candidate_sha'];rows(e['fit'][str(i)],D,'D_fit_'+str(i))
  if e.get('seal'):
   assert D is not None and data_sha256(D)==e['seal']['direct_sha'] and all(z['completed_correct'] for z in e['fit'][str(len(e['solves'])-1)]['report']['rows']);q=torch.load(a.candidate,weights_only=False,map_location='cpu');R=A.clone();R[:,q['columns']]=q['candidate_columns'];assert data_sha256(R)==e['seal']['direct_sha'];out['initial_D_admitted']=True;out['initial_D_sha']=data_sha256(R)
 else:assert not e.get('seal')
 out['physical_ticks']=out['training_ticks']+out['fit_ticks'];a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
