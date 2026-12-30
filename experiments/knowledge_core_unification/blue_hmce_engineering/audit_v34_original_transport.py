#!/usr/bin/env python3
"""Verify compact source-vector hashes against original V33 detached outputs."""
import argparse,gzip,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('v29',type=Path);p.add_argument('v33',type=Path);p.add_argument('compact',type=Path,nargs='+');a=p.parse_args()
r=json.loads(gzip.decompress(a.v29.read_bytes()));v=json.loads(gzip.decompress(a.v33.read_bytes()));src={z['raw_sha']:(str(z['seed']),z['key'])for z in r['source_records']};d={}
for seed,data in v['cohorts'].items():
 for mode,z in data.items():
  for x in z['receipts']:d[seed,mode,x['key']]=x['q_sha']
res={}
for f in a.compact:
 raw=gzip.decompress(f.read_bytes());b=json.loads(raw);out={}
 for mode,x in b['results'].items():
  name='adaptive_hypothesis'if mode=='adaptive'else mode
  out[mode]=sum(z['dense_q_sha']==z['compact_q_sha']==d[src[z['source']][0],name,src[z['source']][1]]for z in x['rows'])
 assert all(n==96 for n in out.values());res[f.name]=dict(raw_sha=hashlib.sha256(raw).hexdigest(),original_v33_transport_exact=out)
print(json.dumps(res,sort_keys=True,indent=2))
