import json,sys,time,zlib
from pathlib import Path
import torch
from benchmark_native_synaptic_bank import fixture,observation
from native_flat_scope import t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from local_margin_credit import CreditPolicy
from private_w_archive import encode,decode,serialize_body,sha,MODES
def run(seed):
 m,l=fixture(seed);base=l.w_projector;root=t_sha(base);b=ExactSynapticBank(l)
 g=torch.Generator().manual_seed(seed+2);p=CreditPolicy('waterfill',cap=256);per={k:BankPermit(l,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B')}
 rows=[];refusals=0;last=None
 for i,k in enumerate(('A','B','A','B','B','A')):
  x=torch.randn(8,generator=g)*.2+3.;a=observation(m,2*i+1,x);permit=per[k]
  with b.scope(k,permit,lambda:permit,writing=True)as w:
   l.predict(a,l.token_ids)
   with p.scope(l,50256):r=l.learn(a,102 if k=='A'else 220,l.token_ids)
  cols,vals,pins=b.banks[k]
  if not len(cols):continue
  receipt=dict(key=k,revision=i+1,source_sha=permit.raw_sha,base_sha=root,cols_sha=pins[0],values_sha=pins[1],full_sha=pins[2]);methods={}
  for mode in MODES:
   t=time.perf_counter();body=serialize_body(base,cols,vals,mode);compress_s=time.perf_counter()-t
   t=time.perf_counter();archive=encode(base,cols,vals,receipt,mode);encode_s=time.perf_counter()-t
   t=time.perf_counter();c,v=decode(base,archive,receipt,sha(archive));decode_s=time.perf_counter()-t
   assert t_sha(c)==pins[0]and t_sha(v)==pins[1]
   methods[mode]=dict(body_bytes=len(body),archive_bytes=len(archive),compress_s=compress_s,encode_protected_s=encode_s,decode_protected_s=decode_s,archive_sha=sha(archive))
   last=(archive,receipt)
  rows.append(dict(key=k,updated=r['updated'],columns=len(cols),raw_payload_bytes=cols.numel()*8+vals.numel()*4,methods=methods))
  assert t_sha(base)==root
 a,receipt=last
 negatives=[(a,{**receipt,'revision':receipt['revision']+1},sha(a)),(a,{**receipt,'key':'foreign'},sha(a)),(a[:-1],receipt,sha(a[:-1])),(a+b'X',receipt,sha(a+b'X')),(a[:-1]+bytes([a[-1]^1]),receipt,sha(a))]
 for raw,exp,pin in negatives:
  try:decode(base,raw,exp,pin)
  except (RuntimeError,ValueError,zlib.error):refusals+=1
  else:raise AssertionError('archive invalid accepted')
 assert t_sha(base)==root;b.close();return dict(seed=seed,rows=rows,refusals=refusals,base_exact=True)
if __name__=='__main__':
 torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
 for seed in(13401,13403):
  out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2))
 out['status']='complete';dest.write_text(json.dumps(out,indent=2))
