"""Post-seal diagnostic only: actual held row transfer of fixed FIT candidate.
No tuning, no updated candidate, no route selection. Requires sealed D hash.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256


def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def margin(s,target):
 c=s.clone();c[target]=-torch.inf;return float(s[target]-c.max()),int(c.argmax())

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--ab',type=Path,required=True);p.add_argument('--d',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 r=json.loads(a.archive.read_text());m=torch.load(a.ab,weights_only=False,map_location='cpu');d=torch.load(a.d,weights_only=False,map_location='cpu');A=m['A'];D=d['D'];assert data_sha256(A)==r['A_sha'] and data_sha256(D)==d['sha']==r['seal']['direct_sha'] and r['seal']['fit_only'] and r['seal']['held_candidates_not_tuned'] and len(r['direct_steps'])==1
 old=r['cases'][0]['id'];new=r['cases'][1]['id'];target=r['direct_steps'][0]['teacher_token'];ds=np.array(r['direct_steps'][0]['score_delta']);cols=r['direct_steps'][0]['active_columns'];fit=r['fit']['direct_A']['rows'];fit_new=next(v for v in fit if v['id']==new and v['position']==0);xfit=unpack(fit_new['x']).astype('f8');X=np.stack([unpack(v['x']) for v in r['fit']['A_projector_old']['rows']]).astype('f8');_,s,q=np.linalg.svd(X,full_matrices=False);q=q[:int(np.sum(s>s[0]*1.e-12))];z=xfit-(xfit@q.T)@q;den=float(z@z)
 rows=[];first={}
 for row in r['arms']['direct_margin']['rows']:
  x=unpack(row['x']);xt=torch.from_numpy(x);sa=xt@A;sd=xt@D;assert data_sha256(sd)==row['scores_sha'];actual_diff=(sd-sa).double().numpy();v=x.astype('f8');gamma=float(v@z/den);expected=gamma*ds
  rec=dict(source=row['id'],position=row['position'],eventful=row['event'],selected=row['selected'],row_sha=row['x']['sha'],transfer_coefficient_from_fit=gamma,changed_columns=cols,expected_active_score_shift=expected.tolist(),actual_active_score_shift=actual_diff[cols].tolist(),max_active_shift_residual=float(np.max(abs(actual_diff[cols]-expected))),out_of_columns_shift_count=int(np.count_nonzero(np.delete(actual_diff,cols))),score_hash_verified=True)
  if row['position']==0:
   first[row['id']]=v;answer=target if row['id']==new else r['fit']['A_projector_old']['rows'][0]['selected'];rec.update(expected_content_from_fit=answer,margin_A=margin(sa,answer)[0],margin_D=margin(sd,answer)[0],fit_new_row_difference_norm=float(np.linalg.norm(v-xfit)),fit_new_row_cos=float(v@xfit/(np.linalg.norm(v)*np.linalg.norm(xfit))))
  rows.append(rec)
 pair=None
 if old in first and new in first:
  x,y=first[old],first[new];pair=dict(exact_equal=bool(np.array_equal(x,y)),difference_norm=float(np.linalg.norm(x-y)),rank=int(np.linalg.matrix_rank(np.stack((x,y)))))
 out=dict(seed=r['seed'],scope='post-seal diagnostic, no fit or candidate alteration',archive_sha=sha256(a.archive.read_bytes()).hexdigest(),sealed_projector_sha=r['seal']['direct_sha'],fit_direction_norm=float(np.linalg.norm(z)),fit_score_delta=ds.tolist(),rows=rows,held_first_source_pair=pair)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
