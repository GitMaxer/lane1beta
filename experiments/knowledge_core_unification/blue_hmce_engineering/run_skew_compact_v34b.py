#!/usr/bin/env python3
"""Compact skew-basis storage and validation-matched CPU profiling."""
import argparse,base64,gzip,json,time
from pathlib import Path
import numpy as np
from compact_skew_operator_v34 import Compact,SkewCompact
from local_identity_geometry_v29 import anchor,unit,project,ANGLE,PROJECTION
from typed_geometry import require,sha,canon

def run(p,source):
 raw=gzip.decompress(p.read_bytes());r=json.loads(raw);vraw=gzip.decompress(source.read_bytes());v=json.loads(vraw);require(r['v29_raw_sha']==sha(vraw),'exact V33 independent source bytes');rows=v['source_records'];x=np.stack([anchor(('v29-native-identity',z['ref']))for z in rows]);q=np.stack([np.frombuffer(base64.b64decode(z['input']['b64']),dtype='<f4')for z in rows]);out={};payloads={}
 for mode,o in r['operator_payloads'].items():
  b=base64.b64decode(o['bytes_b64']);require(sha(b)==o['sha256'],'exact dense operator payload');j=np.frombuffer(b,dtype='<f8').reshape(64,64);c=SkewCompact(j,16);dense=x@j.T;alt=c.apply(x);err=float(np.max(np.abs(dense-alt)));require(err<1e-11,'actual literal identity source vector operator parity');n=0;maxq=0.;allrows=[]
  for z,a,d,cc,qq in zip(rows,x,dense,alt,q):
   sign=1 if z['role']=='sender'else -1;h0=np.sqrt(PROJECTION)*a+sign*np.sqrt(1-PROJECTION)*d;h1=np.sqrt(PROJECTION)*a+sign*np.sqrt(1-PROJECTION)*cc;u=unit(qq);mag=np.linalg.norm(qq.astype(np.float64));y0=(mag*(np.cos(ANGLE)*u+np.sin(ANGLE)*project(h0,u))).astype('<f4');y1=(mag*(np.cos(ANGLE)*u+np.sin(ANGLE)*project(h1,u))).astype('<f4');delta=float(np.max(np.abs(y0.astype(np.float64)-y1.astype(np.float64))));maxq=max(maxq,delta);n+=y0.tobytes()==y1.tobytes();allrows.append(dict(source=z['raw_sha'],dense_q_sha=sha(y0.tobytes()),compact_q_sha=sha(y1.tobytes()),max_abs=delta))
  require(maxq<3e-7,'exact represented native64 tolerance, no native owner');out[mode]=dict(c.receipt,source_count=len(rows),actual_source_operator_max_abs=err,transport_byte_exact=n,transport_max_abs=maxq,rows=allrows);payloads[mode]=dict(basis_b64=base64.b64encode(c.basis.astype('<f8').tobytes()).decode(),upper_b64=base64.b64encode(c.upper.astype('<f8').tobytes()).decode(),factor_sha=c.receipt['factor_sha'])
 return dict(scope='compact shared skew basis representation of V33 actual stored operators; detached; V33 adaptive gate failed and remains inactive',v33_raw_sha=sha(raw),v29_raw_sha=sha(vraw),results=out,factor_payloads=payloads,native_updates=0,release_permitted=False)
def profile(p):
 r=json.loads(gzip.decompress(p.read_bytes()));x=np.random.default_rng(3401).normal(size=(4096,64));out={}
 for mode,o in r['operator_payloads'].items():
  j=np.frombuffer(base64.b64decode(o['bytes_b64']),dtype='<f8').reshape(64,64);c=Compact(j,16);s=SkewCompact(j,16)
  def dense():
   require(x.shape[-1]==64 and np.isfinite(x).all(),'finite last dimension native64')
   return x@j.T
  f={'dense_guarded':dense,'compact_padded':lambda:c.apply(x),'skew_compact':lambda:s.apply(x)}
  if mode=='fixed':f['signed_pair_only']=lambda:c.pairs.apply(x)
  for g in f.values():g();g()
  times={k:[]for k in f}
  for i in range(35):
   for name,g in (list(f.items())if i%2==0 else list(reversed(list(f.items())))):
    start=time.perf_counter_ns();y=g();elapsed=time.perf_counter_ns()-start;require(y.shape==x.shape,'profile shape');times[name].append(elapsed/1e6)
  out[mode]={k:dict(median_ms=float(np.median(z)),p10_ms=float(np.quantile(z,.1)),p90_ms=float(np.quantile(z,.9)))for k,z in times.items()}
 return dict(scope='detached CPU NumPy float64 4096x64 synthetic batch, 35 repeats warmup2 alternating order; every path validates finite native64 once; concurrent native owners may affect timing; no native physical/energy claims',results=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('v33',type=Path);p.add_argument('v29',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);p.add_argument('--profile',type=Path);a=p.parse_args();d=run(a.v33,a.v29);raw=canon(d);a.full.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0));out=dict(d,results={k:{i:v for i,v in z.items()if i!='rows'}for k,z in d['results'].items()});out.pop('factor_payloads');out.update(raw_sha=sha(raw),gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(out,sort_keys=True))
 if a.profile:a.profile.write_text(json.dumps(profile(a.v33),sort_keys=True,indent=2,allow_nan=False)+'\n')
