import sys,json,time,zlib,struct
from pathlib import Path
import torch
from benchmark_native_synaptic_bank import fixture,observation
from native_flat_scope import t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from cached_native_synaptic_bank import reconstructed_sha
from local_margin_credit import CreditPolicy
from private_w_archive import MODES,sha
from hardened_private_w_archive import encode,decode,canon
def parts(a):
 n=struct.unpack('>I',a[6:10])[0];h=json.loads(a[10:10+n]);j=10+n+8*h['n'];return h,a[10+n:j],a[j:]
def rebuild(h,ix,body,header=None):
 if header is None:header=canon(h)
 return b'ORPW1\0'+struct.pack('>I',len(header))+header+ix+body
def run(seed):
 m,l=fixture(seed);base=l.w_projector;root=t_sha(base);b=ExactSynapticBank(l);g=torch.Generator().manual_seed(seed+2);p=CreditPolicy('waterfill',cap=256)
 permit=BankPermit(l,'A','obs-A',0,'a'*64,'b'*64,object());rows=[];last=None
 for i in range(3):
  a=observation(m,2*i+1,torch.randn(8,generator=g)*.2+3.)
  with b.scope('A',permit,lambda:permit,writing=True)as w:
   l.predict(a,l.token_ids)
   with p.scope(l,50256):r=l.learn(a,102,l.token_ids)
  cols,vals,pins=b.banks['A']
  if not len(cols):continue
  receipt=dict(key='A',revision=i+1,source_sha=permit.raw_sha,base_sha=root,cols_sha=pins[0],values_sha=pins[1],full_sha=pins[2]);methods={}
  for mode in MODES:
   t=time.perf_counter();a=encode(base,cols,vals,receipt,mode);enc=time.perf_counter()-t
   t=time.perf_counter();c,v=decode(base,a,receipt,sha(a));dec=time.perf_counter()-t
   assert t_sha(c)==pins[0]and t_sha(v)==pins[1];methods[mode]=dict(bytes=len(a),protected_encode_s=enc,protected_decode_s=dec);last=(a,receipt,cols,vals)
  rows.append(dict(updated=r['updated'],columns=len(cols),methods=methods))
 a,receipt,cols,vals=last;h,ix,body=parts(a);n=h['n'];bad=[]
 bad.append((a,{**receipt,'revision':receipt['revision']+1},sha(a),base,'stale_revision'))
 bad.append((a,{**receipt,'source_sha':'c'*64},sha(a),base,'foreign_source'))
 wrong=base.detach().clone();wrong[0,0]+=1;bad.append((a,receipt,sha(a),wrong,'wrong_receiver_base'))
 bad.append((a,receipt,'0'*64,base,'wrong_outer_pin'))
 def add(name,hh,ii,bb,header=None):
  ar=rebuild(hh,ii,bb,header);bad.append((ar,receipt,sha(ar),base,name))
 add('duplicate_header',h,ix,body,b'{"version":1,'+canon(h)[1:])
 add('noncanonical_header',h,ix,body,json.dumps(h,indent=2).encode())
 oversized=zlib.compress(b'\0'*(32*((516*n+7)//8)+4096),6);add('oversized_correctly_hashed',{**h,'body_sha':sha(oversized)},ix,oversized)
 trailing=body+zlib.compress(b'bad');add('trailing_correctly_hashed',{**h,'body_sha':sha(trailing)},ix,trailing)
 if n>=2:
  dup=ix[:8]+ix[:8]+ix[16:];add('duplicate_index',{**h,'indices_sha':sha(dup)},dup,body)
 out=struct.pack('>q',50257)+ix[8:];add('out_of_range_index',{**h,'indices_sha':sha(out)},out,body)
 refusals=[]
 for ar,exp,outer,receiver,name in bad:
  try:decode(receiver,ar,exp,outer)
  except (RuntimeError,ValueError):refusals.append(name)
  else:raise AssertionError(name)
 del wrong
 # Exact signed-zero detached candidate using actual base and same column geometry.
 vals=vals.clone();vals[0,0]=-0.;rec={**receipt,'values_sha':t_sha(vals),'full_sha':reconstructed_sha(base,cols,vals)}
 for mode in MODES:
  ar=encode(base,cols,vals,rec,mode);_,v=decode(base,ar,rec,sha(ar));assert t_sha(v)==rec['values_sha']and bool(torch.signbit(v[0,0]))
 assert t_sha(base)==root;b.close();return dict(seed=seed,rows=rows,refusals=refusals,signed_zero_modes=5,base_exact=True)
if __name__=='__main__':
 torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
 for seed in(13701,13703):
  out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2))
 out['status']='complete';dest.write_text(json.dumps(out,indent=2))
