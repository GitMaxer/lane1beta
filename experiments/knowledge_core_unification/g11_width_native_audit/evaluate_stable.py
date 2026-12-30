"""Evaluate width-conserved binding on actual archived afferent blocks only.
This does NOT replay native decoder choices, W values or physiology; no targets.
"""
import argparse,json,pathlib,numpy as np
from audit_width import parse,ARMS,l2,stat
from stable_basis import initialize,reduced_basis,binding

def assess(base,scale):
 a=parse(base,256);b=parse(scale,512);B,E,T=initialize(256,4057);B2,E2,T2=initialize(512,4057);z=np.zeros(64);R1,R2=reduced_basis(E),reduced_basis(E2);m={}
 for arm in ARMS:
  ks=[k for k in a['panels']if k[:2]==(arm,'pre')];x=[];y=[];controls=[]
  # Counterbalance a shared different identity-blind seed as a negative control:
  # independent random bases retain width-sensitive binding, no label information.
  _,E3,_=initialize(512,4058);R3=reduced_basis(E3)
  for k in ks:
   v=a['panels'][k]['read'];w=b['panels'][k]['read'];x.append(l2(v[128:384],w[128:384]));y.append(l2(binding(v[:64],z,R1),binding(w[:64],z,R2)));controls.append(l2(binding(v[:64],z,R1),binding(w[:64],z,R3)))
  m[arm]={'historical_actual_binding_L2':stat(x),'stable_reference_binding_L2':stat(y),'independent_basis_sham_binding_L2':stat(controls)}
 return dict(scope='detached float64 initialization reference on actual known pristine afferent receipts, not an actual counterfactual W/score or native learning',seed=4057,raws=[a['raw_sha'],b['raw_sha']],basis256_vs512_equal=bool(np.array_equal(B,B2)),temporal256_vs512_equal=bool(np.array_equal(T,T2)),effective_basis_max_abs=float(np.max(np.abs(R1-R2))),arms=m,activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=pathlib.Path);p.add_argument('scale',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();r=assess(a.base,a.scale);a.out.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n');print(r)
