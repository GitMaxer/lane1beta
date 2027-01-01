"""Independent actual full vocabulary ordered score reconstruction, no native ticks."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256

def audit(path,native_dir,math_dir):
 raw=path.read_bytes();x=json.loads(raw);seed=x['seed'];assert x['status']=='complete'
 if path.with_suffix('.weights_local.pt').exists():
  p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');A,B,D=p['A'],p['B'],p['D'];assert data_sha256(A)==p['A_sha'] and data_sha256(B)==p['B_sha']
 else:
  p=torch.load(native_dir/f'capture_{seed}.ABP_local.pt',weights_only=False,map_location='cpu');A,B=p['A'],p['B'];cand=torch.load(math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert data_sha256(A)==cand['base_sha']
 assert data_sha256(D)==x['seal']['D_sha'];rows=[]
 def check(label,read,W):
  for r in read['rows']:
   t=torch.from_numpy(unpack(r['x']).copy());scores=t@W;assert data_sha256(scores)==r['scores_sha'] and int(scores.argmax())==r['winner'];rows.append(dict(arm=label,id=r['id'],position=r['position'],scores_sha=r['scores_sha']))
 check('A_initial',x['A_original_baseline'],A);check('B_stock',x['fit']['B_stock'],B);check('B_prior',x['fit']['B_prior'],A);check('D_committed',x['fit']['D_committed'],p.get('D_first',D));
 if 'D_joint' in x['fit']:check('D_joint',x['fit']['D_joint'],D)
 for p in x['cases']:
  check('original_lexical',p['original_lexical']['read'],D)
  for a in p['arms']:
   if a['status']=='complete':check(a['mode'],a['read'],D)
 return dict(seed=seed,horizon=x.get('horizon',8),raw_sha=sha256(raw).hexdigest(),score_rows=len(rows),scores=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[audit(x,a.native_dir,a.math_dir) for x in a.inputs];a.out.write_text(json.dumps(r,indent=2));print(sum(x['score_rows'] for x in r))
