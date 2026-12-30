#!/usr/bin/env python3
"""Lossless actual typed-field gzip slice archive, independent raw readback.
No native runtime state or normalization; original files retained.
"""
import argparse,gzip,hashlib,json,tempfile
from pathlib import Path
BLOCK=8*1024*1024

def require(c,m):
 if not c:raise RuntimeError(m)
def pack(raw,fields,out):
 ix=[];terminal=None
 with raw.open('rb')as f:
  for l in f:
   require(l.endswith(b'\n'),'complete actual raw boundary');r=json.loads(l)
   if r['stage']=='typed_owner_fields':ix.append(r['field_index'])
   if r['stage']=='terminal':terminal=r
 require(terminal is not None,'actual terminal before field archive');results=[];out.mkdir(parents=True,exist_ok=True)
 for x in ix:
  src=fields/x['file'];require(src.stat().st_size==x['gzip_bytes'],'actual typed gzip length');gh=hashlib.sha256();parts=[]
  with src.open('rb')as f:
   for i in range(1000):
    b=f.read(BLOCK)
    if not b:break
    name=x['file']+f'.part{i:02d}';p=out/name
    with p.open('xb')as g:g.write(b)
    gh.update(b);parts.append(dict(path=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
  require(gh.hexdigest()==x['gzip_sha'],'exact compressed export SHA');h2=hashlib.sha256()
  with tempfile.TemporaryDirectory(dir=out)as td:
   combined=Path(td)/x['file'];
   with combined.open('xb')as g:
    for p in parts:
     b=(out/p['path']).read_bytes();require(len(b)==p['bytes']and hashlib.sha256(b).hexdigest()==p['sha256'],'exact persisted field part SHA');h2.update(b);g.write(b)
   require(h2.hexdigest()==x['gzip_sha'],'exact rejoined gzip SHA');rh=hashlib.sha256();n=0
   with gzip.open(combined,'rb')as f:
    for b in iter(lambda:f.read(1<<20),b''):rh.update(b);n+=len(b)
   require(rh.hexdigest()==x['raw_sha']and n==x['raw_bytes'],'exact recombined complete typed raw field JSON bytes SHA')
  results.append(dict(field_index=x,parts=parts,lossless_replay=True))
 p=out/'V23_FIELD_4057_TREES.index.json';d=dict(exports=results,terminal_status=terminal['status'],scope='lossless exact actual typed field gzip portions; concatenate each group in order, keep original filenames; original files retained')
 with p.open('x')as f:json.dump(d,f,sort_keys=True,separators=(',',':'))
 return d
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('fields',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=pack(a.raw,a.fields,a.out);print(json.dumps(d,sort_keys=True))
