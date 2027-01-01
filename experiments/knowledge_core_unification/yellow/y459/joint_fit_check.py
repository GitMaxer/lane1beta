"""Check whether already-sealed first-content optimum also satisfies earned EOS.
If so, it is optimum for joint superset (same guard and old constraints).
Static FIT audit only; no re-solving/tuning after evaluation seal.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);p.add_argument('--matrices',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 cap=json.loads(a.capture.read_text());e=json.loads(a.eval.read_text());m=torch.load(a.matrices,weights_only=False,map_location='cpu');c=torch.load(a.candidate,weights_only=False,map_location='cpu');A=m['A'];assert data_sha256(A)==cap['A_sha']==c['base_sha'];D=A.clone();D[:,c['columns']]=c['candidate_columns'];assert data_sha256(D)==c['candidate_sha'];assert e['fit']['direct_content']['fit'] and e['fit']['direct_content']['rollback_exact']
 rows=e['fit']['direct_content']['rows'];old_ids={v['id'] for v in cap['old_rows']};new={v['id']:v for v in cap['new_rows']};result=[];prefix_exact=True;eos_ok=True
 for r in rows:
  x=unpack(r['x']);s=torch.from_numpy(x)@D;argmax=int(s.argmax());assert argmax==r['selected'] and r['event'] and r['native_eventful']
  if 'scores_sha' in r:assert data_sha256(s)==r['scores_sha']
  target=r['selected'] if r['id'] in old_ids else new[r['id']]['teacher_token'] if r['position']==0 else 50256
  other=s.clone();other[target]=-torch.inf;margin=float(s[target]-other.max())
  if r['id'] in new:
   if r['position']==0:prefix_exact=prefix_exact and r['selected']==target and r['x']['sha']==new[r['id']]['x']['sha']
   elif r['position']==1:eos_ok=eos_ok and r['selected']==50256 and margin>=.020002-1e-6 # native FP32 verification tolerance only
   else:eos_ok=False
  result.append(dict(id=r['id'],position=r['position'],eventful=True,target=target,selected=argmax,margin=margin,hard_competitor=int(other.argmax()),actual_row_sha=r['x']['sha'],score_sha=data_sha256(s)))
 old=np.stack([unpack(r['x']) for r in cap['old_rows']]).astype('f8');X=[];ys=[]
 for r in rows:
  if r['id'] in new:
   X.append(unpack(r['x']).astype('f8'));ys.append(new[r['id']]['teacher_token'] if r['position']==0 else 50256)
 # Ideal static score check on represented D in FP64 chunks, independent of
 # native floating matmul order, to close guarded-joint subset optimum proof.
 X=np.stack(X);score=np.concatenate([X@D[:,i:i+4096].numpy().astype('f8') for i in range(0,D.shape[1],4096)],axis=1);yy=np.array(ys);comp=score.copy();comp[np.arange(len(yy)),yy]=-np.inf;mm=score[np.arange(len(yy)),yy]-comp.max(1)
 # Conservative ideal-versus-represented bound: each rounded FP32 column
 # differs from its real pre-rounding optimum by at most half the larger
 # adjacent representable spacing (IEEE nearest rounding). EOS margin
 # slack far exceeds this bound; first rows were KKT-feasible already.
 cols=np.asarray(c['columns']);represented=c['candidate_columns'].numpy();hi=np.nextafter(represented,np.float32(np.inf)).astype('f8');lo=np.nextafter(represented,np.float32(-np.inf)).astype('f8');rb=.5*np.maximum(hi-represented.astype('f8'),represented.astype('f8')-lo);error_norm=float(np.max(np.linalg.norm(rb,axis=0),initial=0.));rounding_margin_bounds=2*np.linalg.norm(X,axis=1)*error_norm;is_eos=yy==50256;ideal_eos_bound_pass=bool(np.all(mm[is_eos]-rounding_margin_bounds[is_eos]>=.020002))
 out=dict(seed=cap['seed'],arm=cap['arm'],scope='read-only FIT earned EOS verification of sealed first-content optimum, no additional fitting',candidate_sha=c['candidate_sha'],prefix_rows_unchanged=bool(prefix_exact),earned_eos_native_guard_within_tolerance=bool(eos_ok),represented_joint_fp64_margins=mm.tolist(),represented_joint_guard_pass=bool(np.min(mm)>=.020002-1.e-7),first_optimum_also_joint_feasible=bool(prefix_exact and np.min(mm)>=.020002-1.e-7 and ideal_eos_bound_pass),rounding_max_column_norm_bound=error_norm,rounding_margin_bounds=rounding_margin_bounds.tolist(),ideal_eos_bound_pass=ideal_eos_bound_pass,rows=result)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
