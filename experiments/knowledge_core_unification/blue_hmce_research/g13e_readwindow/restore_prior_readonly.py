"""Reconstruct the exact pinned published donor raw only, fresh destination."""
from pathlib import Path
import gzip, hashlib, json, shutil, sys, tempfile
INDEX_SHA='fe80f71f936aab117ef2c774eae74fdd8fdc7e2e9b445d4ce2064c312790c6cb'
RAW_SHA='10f5eaecabbe645b128b20341781cc96ca3a120dd011754a0c2aeb184c5ef6a5'
RAW_BYTES=123203271
RAW_LINES=915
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
 require(len(row['parts'])==4 and row['raw_sha256']==RAW_SHA and row['raw_bytes']==RAW_BYTES and row['raw_lines']==RAW_LINES,'frozen donor raw schema')
 require(not out.exists() and shutil.disk_usage(out.parent).free>=2*1024**3,'fresh exclusive output, sufficient disk')
 digest_concat=hashlib.sha256()
 try:
  with tempfile.TemporaryFile(dir=out.parent)as gz:
   for i,part in enumerate(row['parts']):
    name=f'G13E_3665_V2_RAW.jsonl.gz.part{i:02}'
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
 print('verified 4 exact published parts, full raw SHA and bytes and line count')
