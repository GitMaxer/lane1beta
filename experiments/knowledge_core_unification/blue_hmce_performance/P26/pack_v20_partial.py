#!/usr/bin/env python3
"""Lossless streaming archive of actual V20 raw, no mutation or rerun."""
import argparse,gzip,hashlib,json,tempfile,shutil
from pathlib import Path
BLOCK=8*1024*1024

def require(c,m):
 if not c:raise RuntimeError(m)
def hash_stream(f):
 h=hashlib.sha256();n=0;lines=0
 while True:
  b=f.read(1024*1024)
  if not b:break
  h.update(b);n+=len(b);lines+=b.count(b'\n')
 return h.hexdigest(),n,lines

def pack(raw,out):
 out.mkdir(exist_ok=True,parents=True);index=out/'V20_4057_PARTIAL_RAW.index.json';require(not index.exists() and not list(out.glob('V20_4057_PARTIAL_RAW.jsonl.gz.part*')),'exclusive archive output');h=hashlib.sha256();n=0;lines=0;terminal=None
 with tempfile.TemporaryDirectory(dir=out)as td:
  packed=Path(td)/'full.gz';replay=Path(td)/'replay.gz'
  with raw.open('rb') as f,packed.open('xb')as g,gzip.GzipFile(fileobj=g,filename='',mode='wb',mtime=0,compresslevel=6)as z:
   for b in f:
    require(b.endswith(b'\n'),'complete actual raw line only');r=json.loads(b);terminal=r if r['stage']=='terminal'else None;h.update(b);n+=len(b);lines+=1;z.write(b)
  require(terminal is None,'partial-only archive must not misclassify actual terminal');parts=[];gh=hashlib.sha256()
  with packed.open('rb')as f:
   for i in range(1000):
    b=f.read(BLOCK)
    if not b:break
    name=f'V20_4057_PARTIAL_RAW.jsonl.gz.part{i:02d}';p=out/name
    with p.open('xb')as g:g.write(b)
    hh=hashlib.sha256(b).hexdigest();gh.update(b);parts.append(dict(path=name,bytes=len(b),sha256=hh))
  # Recombine actual on-disk parts and independently stream decompression.
  gh2=hashlib.sha256()
  with replay.open('xb')as f:
   for p in parts:
    b=(out/p['path']).read_bytes();require(len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'],'exact archived part hash');gh2.update(b);f.write(b)
  require(gh2.hexdigest()==gh.hexdigest(),'exact recombined archive compressed hash')
  with gzip.open(replay,'rb')as g:rh,rn,rl=hash_stream(g)
  require((rh,rn,rl)==(h.hexdigest(),n,lines),'exact raw SHA/bytes/lines after decompression')
  require(raw.stat().st_size==n,'raw terminal stable during archive')
  info=dict(raw_sha256=rh,raw_bytes=rn,raw_lines=rl,gzip_concat_sha256=gh.hexdigest(),parts=parts,terminal_status=None,scope='lossless observed complete-line partial source_cue pre prefix; no terminal and no inferred status; original retained')
  with index.open('x')as f:f.write(json.dumps(info,sort_keys=True,separators=(',',':'))+'\n')
  return info
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=pack(a.raw,a.out);print(json.dumps(d,sort_keys=True))
