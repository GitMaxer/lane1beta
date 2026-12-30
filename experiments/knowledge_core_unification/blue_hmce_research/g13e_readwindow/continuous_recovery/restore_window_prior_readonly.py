"""Reconstruct the exact pinned published donor raw only, fresh destination."""
from pathlib import Path
import gzip, hashlib, json, shutil, sys, tempfile
INDEX_SHA='ffc1a5f0cf176a71a44a5b44374efbca827b3b43db997613da0c068d8db14ab8'
RAW_SHA='8e5c17c627202ed1e2a8d0e2cdb577a95d2f081b1458e1af40e482971c7da4e1'
RAW_BYTES=97723651
RAW_LINES=434
def require(v,why):
 if not v: raise RuntimeError(why)
def chunks(f): return iter(lambda:f.read(1<<20), b'')
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in chunks(f):h.update(b)
 return h.hexdigest()
def restore(index,out):
 value=index.read_bytes()
 require(hashlib.sha256(value).hexdigest()==INDEX_SHA,'exact published part index')
 row=json.loads(value)
 require(len(row['parts'])==5 and row['raw_sha256']==RAW_SHA and row['raw_bytes']==RAW_BYTES and row['raw_lines']==RAW_LINES,'frozen donor raw schema')
 require(not out.exists() and shutil.disk_usage(out.parent).free>=2*1024**3,'fresh exclusive output, sufficient disk')
 digest_concat=hashlib.sha256()
 try:
  with tempfile.TemporaryFile(dir=out.parent)as gz:
   for i,part in enumerate(row['parts']):
    name=f'G13E_READWINDOW_3665_RAW.jsonl.gz.part{i:02}'
    require(part['path']==name,'exact ordered part name')
    p=index.parent/name
    require(p.stat().st_size==part['bytes'],'exact part bytes')
    h=hashlib.sha256()
    with p.open('rb')as f:
     for b in chunks(f):h.update(b);digest_concat.update(b);gz.write(b)
    require(h.hexdigest()==part['sha256'],'exact part digest')
   require(digest_concat.hexdigest()==row['gzip_concat_sha256'],'exact assembled gzip')
   gz.seek(0)
   h=hashlib.sha256();n=0;z=0
   with gzip.GzipFile(fileobj=gz,mode='rb')as f,out.open('xb')as o:
    for b in chunks(f):
     z+=len(b);n+=b.count(b'\n')
     require(z<=RAW_BYTES,'strict decompression byte bound')
     h.update(b);o.write(b)
   require(z==RAW_BYTES and n==RAW_LINES and h.hexdigest()==RAW_SHA,'exact donor raw')
 except BaseException:
  out.unlink(missing_ok=True)
  raise
if __name__=='__main__':
 require(len(sys.argv)==3,'index/output')
 restore(Path(sys.argv[1]),Path(sys.argv[2]))
 print('verified 5 exact published parts, full raw SHA and bytes and line count')
