"""Read-only post-seal verification of held actual full-vocab trajectories.
No solver or candidate change, no held labels enter any optimization.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def margin(s,target):
 c=s.clone();c[target]=-torch.inf;return float(s[target]-c.max()),int(c.argmax())

def geometry(rows,info):
 rr=[(r['id'],info[r['id']]['source'],unpack(r['x']).astype('f8')) for r in rows if r['position']==0]
 pairs=[]
 for (i,s,a),(j,t,b) in combinations(rr,2):pairs.append(dict(a=i,b=j,same_source=s==t,exact=bool(np.array_equal(a,b)),difference_norm=float(np.linalg.norm(a-b)),cos=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))))
 return dict(rank=int(np.linalg.matrix_rank(np.stack([v for _,_,v in rr]))),pairs=pairs)

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);p.add_argument('--matrices',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 cap=json.loads(a.capture.read_text());e=json.loads(a.eval.read_text());m=torch.load(a.matrices,weights_only=False,map_location='cpu');c=torch.load(a.candidate,weights_only=False,map_location='cpu');A=m['A'];assert data_sha256(A)==cap['A_sha']==c['base_sha'];D=A.clone();D[:,c['columns']]=c['candidate_columns'];assert data_sha256(D)==c['candidate_sha']==e['seal']['direct_sha'] and e['seal']['fit_only'] and e['seal']['held_candidates_not_tuned'] and e['status']=='complete'
 info={x['id']:x for x in e['held']};old_target=next(r['selected'] for r in cap['old_rows'] if r['position']==0);new_target=cap['new_rows'][0]['teacher_token'];Arows=np.stack([unpack(r['x']).astype('f8') for r in cap['old_rows']]);X=np.stack([unpack(r['x']).astype('f8') for r in cap['new_rows']]);_,s,q=np.linalg.svd(Arows,full_matrices=False);q=q[:int(np.sum(s>s[0]*1.e-12))];Z=X-(X@q.T)@q;zp=np.linalg.pinv(Z);delta=c['candidate_columns'].numpy().astype('f8')-A[:,c['columns']].numpy().astype('f8');fit_delta=X@delta
 rows=[];data=e['arms']['direct_margin'];completed={r['case_id']:r for r in data['report']['rows']}
 for r in data['rows']:
  x=unpack(r['x']);v=x.astype('f8');t=torch.from_numpy(x);sa=t@A;sd=t@D;assert data_sha256(sd)==r['scores_sha'] and int(sd.argmax())==r['winner']==r['selected'];meta=info[r['id']];target=old_target if meta['phase']=='A' and r['position']==0 else new_target if r['position']==0 else 50256 if completed[r['id']]['completed_correct'] and completed[r['id']]['learned_eos'] else None
  coef=(v-(v@q.T)@q)@zp;pred=coef@fit_delta;actual=v@delta
  rec=dict(id=r['id'],source=meta['source'],position=r['position'],eventful=r['event'],selected=r['selected'],completed_correct=completed[r['id']]['completed_correct'],score_sha=r['scores_sha'],fit_transfer_coefficients=coef.tolist(),fit_transfer_sum=float(coef.sum()),predicted_score_delta=pred.tolist(),represented_score_delta=actual.tolist(),max_transfer_residual=float(np.max(abs(pred-actual))))
  if target is not None:rec.update(target=target,margin_A=margin(sa,target)[0],margin_D=margin(sd,target)[0],hard_competitor_D=margin(sd,target)[1])
  rows.append(rec)
 first_a={r['id']:r['x']['sha'] for r in e['arms']['A_projector']['rows'] if r['position']==0};first_d={r['id']:r['x']['sha'] for r in data['rows'] if r['position']==0}
 out=dict(seed=e['seed'],arm=e['arm'],scope='post-seal held actual read-only audit; no candidate changes',eval_sha=sha256(a.eval.read_bytes()).hexdigest(),sealed_sha=e['seal']['direct_sha'],exact_score_receipts=len(rows),rows=rows,first_rows_A_D_exact={k:first_a[k]==first_d[k] for k in first_d},held_first_geometry=geometry(data['rows'],info),held_A_projector_geometry=geometry(e['arms']['A_projector']['rows'],info))
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
