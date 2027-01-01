"""Transparent deterministic row partition; exact original JSON reconstruction."""
from pathlib import Path
import hashlib,json

def enc(obj):return json.dumps(obj,indent=1,sort_keys=True).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def split(path):
 orig=path.read_bytes();w=json.loads(orig);hdr={k:v for k,v in w.items() if k!='rows'};chunks=[];rows=[]
 for r in w['rows']:
  if rows and len(enc(rows+[r]))>400000:chunks.append(rows);rows=[]
  rows.append(r)
 if rows:chunks.append(rows)
 parts=[]
 for j,rows in enumerate(chunks):
  item=dict(filename=path.name,full_sha256=sha(orig),header=hdr,index=j,total=len(chunks),rows=rows);p=Path(f'evidence-{path.stem}-c{j:02d}.json');data=enc(item)
  if len(data)>500000:raise ValueError('oversized transparent row chunk')
  p.write_bytes(data);parts.append(p)
 if reconstruct(parts)!=orig:raise ValueError('reconstruction differs')
 return parts
def reconstruct(paths):
 data=sorted((json.loads(p.read_bytes()) for p in paths),key=lambda p:p['index']);first=data[0]
 if [p['index'] for p in data]!=list(range(first['total'])) or any(any(p[k]!=first[k] for k in ('filename','full_sha256','header','total')) for p in data):raise ValueError('foreign/missing part')
 orig=enc(first['header']|{'rows':[r for p in data for r in p['rows']]})
 if sha(orig)!=first['full_sha256']:raise ValueError('reconstructed SHA mismatch')
 return orig
if __name__=='__main__':
 for path in sorted(Path('.').glob('world-8091*.json')):
  if path.stat().st_size>500000:
   p=split(path);print(path,len(p),sha(path.read_bytes()),sum(x.stat().st_size for x in p))
