"""Independent actual multi-template FIT capture solve; no held rows read.
Local native snapshots only. Sparse candidate columns saved locally for
prospective eval if represented full-vocabulary old/new gates pass.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
if __package__:
 from .multi_margin import solve
else:
 from multi_margin import solve

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha']
 return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def norm_delta(a,b):
 return math.sqrt(sum(float(((a[:,i:i+2048].double()-b[:,i:i+2048].double())**2).sum()) for i in range(0,a.shape[1],2048)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--matrices',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate',type=Path);p.add_argument('--scope',default='fit_only');a=p.parse_args();torch.set_num_threads(1)
 x=json.loads(a.capture.read_text());m=torch.load(a.matrices,weights_only=False,map_location='cpu');A,B,P=m['A'],m['B'],m['P'];assert data_sha256(A)==x['A_sha'] and data_sha256(B)==x['B_sha'] and data_sha256(P)==x['P_sha'] and list(m['token_ids'])==list(range(50257))
 assert x['status']=='ready_fit_solver' and x['fit_gate']['old_complete'] and x['fit_gate']['new_first_eventful_all'] and x['fit_gate']['old_rows']==len(x['old_rows']) and x['fit_gate']['new_first_rows']==len(x['new_rows'])
 old=np.stack([unpack(r['x']) for r in x['old_rows']]);new=np.stack([unpack(r['x']) for r in x['new_rows']]);targets=[r['teacher_token'] for r in x['new_rows']];assert all(r['position']==0 for r in x['new_rows']);cap=norm_delta(A,B)
 r=solve(A.numpy(),old,new,targets,eos_id=50256,eventful=[True]*len(new),earned_eos=[False]*len(new),cap=cap,scope=a.scope)
 out={k:v for k,v in r.__dict__.items() if k not in ('candidate_columns','delta_columns')};out.update(seed=x['seed'],arm=x['arm'],capture_sha=sha256(a.capture.read_bytes()).hexdigest(),A_native_sha=x['A_sha'],B_native_sha=x['B_sha'],P_native_sha=x['P_sha'],stock_cap_fp64=cap,old_row_shas=[v['x']['sha'] for v in x['old_rows']],new_row_shas=[v['x']['sha'] for v in x['new_rows']],targets=targets)
 if r.status=='fit_only_candidate':
  D=A.clone();D[:,list(r.columns)]=torch.from_numpy(r.candidate_columns.copy());s0=torch.from_numpy(old)@A;s1=torch.from_numpy(old)@D;drift=float((s1-s0).abs().max());margins=[];winners=[]
  # Match actual per-row native GEMV arithmetic (batch GEMM can differ).
  drift0=0.
  for v in old:
   vt=torch.from_numpy(v);drift0=max(drift0,float((vt@A-vt@D).abs().max()))
  for v,t in zip(new,targets):
   s=torch.from_numpy(v)@D;o=s.clone();o[t]=-torch.inf;margins.append(float(s[t]-o.max()));winners.append(int(s.argmax()))
  rn=norm_delta(A,D);out.update(native_projected_sha=data_sha256(D),native_fit_margins=margins,native_fit_winners=winners,native_old_batch_drift=drift,native_old_per_row_drift=drift0,native_displacement=rn)
  admitted=min(margins)>=.02 and winners==targets and max(drift,drift0)<=2e-6 and rn<=cap*(1+1e-8)
  out['native_represented_gate']='admitted_fit_candidate' if admitted else 'refused'
  if admitted and a.candidate is not None:torch.save(dict(columns=list(r.columns),candidate_columns=torch.from_numpy(r.candidate_columns.copy()),base_sha=x['A_sha'],candidate_sha=data_sha256(D),cap=cap,fit_only=True,old_row_shas=out['old_row_shas'],new_row_shas=out['new_row_shas']),a.candidate)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
