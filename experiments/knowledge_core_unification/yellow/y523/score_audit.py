"""Reconstruct every actual FIT/HELD full vocabulary score receipt offline."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256

def audit(path):
 raw=path.read_bytes();x=json.loads(raw);p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');A,B,D,Dfirst=p['A'],p['B'],p['D'],p['D_first'];assert data_sha256(A)==p['A_sha'] and data_sha256(B)==p['B_sha'] and data_sha256(D)==p['D_sha'];rows=[]
 def check(label,read,W):
  for r in read['rows']:
   t=torch.from_numpy(unpack(r['x']).copy());scores=t@W;assert data_sha256(scores)==r['scores_sha'] and int(scores.argmax())==r['winner'];rows.append(dict(arm=label,id=r['id'],position=r['position'],scores_sha=r['scores_sha']))
 check('A_initial',x['A_original_baseline'],A);check('B_stock',x['fit']['B_stock'],B);check('B_prior',x['fit']['B_prior'],A);check('D_committed',x['fit']['D_committed'],Dfirst)
 if 'D_joint' in x['fit']:check('D_joint',x['fit']['D_joint'],D)
 def panel(label,docs,W):
  for v in docs:
   check(label+'_lexical0',v['lexical0'],W)
   for k in ('carrier_lexical','measured'):
    a=v[k]
    if a['status']=='complete':check(label+'_'+k,a['read'],W)
 panel('robust_initial',x.get('robust_initial',[]),D)
 for rr in x.get('robust_rounds',[]):
  if 'candidate_columns_bytes' not in rr:continue
  C=D.clone();cols=rr['columns'];C[:,cols]=torch.from_numpy(unpack(rr['candidate_columns_bytes']).copy());assert data_sha256(C)==rr['candidate_sha'];panel('round'+str(rr['index']),rr.get('fit',[]),C)
 if x['status']=='complete':
  R=p['Robust'];assert data_sha256(R)==x['seal']['candidate_sha']
  for arm,pan in x['held_arms'].items():
   W=D if arm=='baseline_D' else R;assert data_sha256(W)==pan['projector_sha']
   for c in pan['cases']:
    check(arm+'_original',c['original_lexical']['read'],W)
    for a in c['arms']:
     if a['status']=='complete':check(arm+'_'+a['mode'],a['read'],W)
 return dict(seed=x['seed'],status=x['status'],raw_sha=sha256(raw).hexdigest(),score_rows=len(rows),scores=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[audit(x) for x in a.inputs];a.out.write_text(json.dumps(r,indent=2));print(sum(x['score_rows'] for x in r))
