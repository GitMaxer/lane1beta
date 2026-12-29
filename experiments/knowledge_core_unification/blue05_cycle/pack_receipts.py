"""Lossless deterministic split gzip JSONL evidence, no files over 48 MiB."""
import argparse,gzip,hashlib,json
from pathlib import Path
LIMIT=48*1024**2
def pack(source,dest):
 dest.mkdir(parents=True,exist_ok=True)
 rawsha=hashlib.sha256();parts=[];n=0;size=0;idx=0;fp=None;gz=None;name=None;partn=0
 def close():
  nonlocal fp,gz
  if gz is None:return
  gz.close();fp.close()
  p=dest/name
  with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  parts.append(dict(file=name,bytes=p.stat().st_size,sha256=sha,raw_bytes=size,lines=partn))
  assert p.stat().st_size<=LIMIT+1024**2
  fp=gz=None
 with source.open('rb')as f:
  for line in f:
   assert len(line)<=LIMIT and line.endswith(b'\n'),'complete single JSON line'
   json.loads(line);rawsha.update(line);n+=1
   if gz is None or size+len(line)>LIMIT:
    close()
    name=f'{source.stem}.part-{idx:03d}.jsonl.gz';idx+=1;size=0;partn=0
    fp=(dest/name).open('xb');gz=gzip.GzipFile(filename='',mode='wb',fileobj=fp,compresslevel=3,mtime=0)
   gz.write(line);size+=len(line);partn+=1
 close()
 out=dict(source_name=source.name,raw_sha256=rawsha.hexdigest(),raw_bytes=source.stat().st_size,lines=n,parts=parts)
 check=hashlib.sha256();lines=0
 for p in parts:
  with gzip.open(dest/p['file'],'rb')as f:
   for line in f:check.update(line);lines+=1
 assert check.hexdigest()==out['raw_sha256'] and lines==n
 (dest/(source.stem+'.index.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(source.name,n,len(parts),out['raw_sha256'])
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();pack(a.source,a.dest)
if __name__=='__main__':main()
