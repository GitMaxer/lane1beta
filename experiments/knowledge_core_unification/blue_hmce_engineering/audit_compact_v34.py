#!/usr/bin/env python3
import argparse,base64,gzip,json,hashlib
from pathlib import Path
import numpy as np
def audit(raw,dense_raw):
 h=lambda b:hashlib.sha256(b).hexdigest();r=json.loads(raw);v=json.loads(dense_raw);assert r['v33_raw_sha']==h(dense_raw);o=v['operator_payloads'];fixed=np.frombuffer(base64.b64decode(o['fixed']['bytes_b64']),dtype='<f8').reshape(64,64);res={};count=0
 for mode,x in r['results'].items():
  z=r['factor_payloads'][mode];j=np.frombuffer(base64.b64decode(o[mode]['bytes_b64']),dtype='<f8').reshape(64,64);cap=x['rank_cap']
  if 'basis_b64'in z:
   a=base64.b64decode(z['basis_b64']);b=base64.b64decode(z['upper_b64']);u=np.frombuffer(a,dtype='<f8').reshape(64,cap);k=np.zeros((cap,cap));k[np.triu_indices(cap,1)]=np.frombuffer(b,dtype='<f8');k-=k.T;d=u@k@u.T
  else:
   a=base64.b64decode(z['left_b64']);b=base64.b64decode(z['right_b64']);d=np.frombuffer(a,dtype='<f8').reshape(64,cap)@np.frombuffer(b,dtype='<f8').reshape(cap,64)
  assert h(a+b)==z['factor_sha']==x['factor_sha'];err=float(np.max(np.abs(fixed+d-j)));assert err<1e-11;assert x['transport_byte_exact']==sum(y['dense_q_sha']==y['compact_q_sha']for y in x['rows'])==len(x['rows'])==96;assert all(y['max_abs']==0.0 for y in x['rows']);count+=96
  res[mode]=dict(rank=x['rank'],max_operator_error=err,transport_exact=96)
 assert not r['release_permitted']and r['native_updates']==0
 return dict(audit='PASS',raw_sha=h(raw),exact_source_transport_records=count,operators=res,scope='independent factor reconstruction and source transport receipt digest comparisons; no native owner')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('dense',type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.raw.read_bytes()),gzip.decompress(a.dense.read_bytes())),sort_keys=True,indent=2))
