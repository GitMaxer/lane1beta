"""Transparent deterministic row partition; exact original JSON reconstruction."""
from pathlib import Path
import hashlib,json

def enc(obj): return json.dumps(obj,indent=1,sort_keys=True).encode()
def sha(data): return hashlib.sha256(data).hexdigest()
def split(path):
 orig=path.read_bytes();w=json.loads(orig);hdr={k:v for k,v in w.items() if k!='phases'};parts=[]
 for i,p in enumerate(w['phases']):
  meta={k:v for k,v in p.items() if k!='rows'};rows=[];chunks=[]
  for row in p['rows']:
   if rows and len(enc(rows+[row]))>350000: chunks.append(rows);rows=[]
   rows.append(row)
  if rows: chunks.append(rows)
  for j,rows in enumerate(chunks):
   part=dict(filename=path.name,full_sha256=sha(orig),header=hdr,phase_index=i,phase_count=len(w['phases']),phase_meta=meta,chunk_index=j,chunk_total=len(chunks),rows=rows)
   dst=Path(f'evidence-{path.stem}-p{i:02d}-c{j:02d}.json');data=enc(part)
   if len(data)>500000: raise ValueError(f'oversized {dst}: {len(data)}')
   dst.write_bytes(data);parts.append(dst)
 if reconstruct(parts)!=orig: raise ValueError('reconstruction differs')
 return parts
def reconstruct(paths):
 data=[json.loads(p.read_bytes()) for p in paths];first=data[0];phases=[]
 for p in data:
  if any(p[k]!=first[k] for k in ('filename','full_sha256','header','phase_count')):raise ValueError('foreign parts')
 for i in range(first['phase_count']):
  chunks=sorted((p for p in data if p['phase_index']==i),key=lambda p:p['chunk_index']);c=chunks[0]
  if len(chunks)!=c['chunk_total'] or [x['chunk_index'] for x in chunks]!=list(range(c['chunk_total'])) or any(x['phase_meta']!=c['phase_meta'] or x['chunk_total']!=c['chunk_total'] for x in chunks):raise ValueError('missing/substituted part')
  phases.append(c['phase_meta']|{'rows':[r for x in chunks for r in x['rows']]})
 result=enc(first['header']|{'phases':phases})
 if sha(result)!=first['full_sha256']:raise ValueError('reconstructed SHA mismatch')
 return result
if __name__=='__main__':
 for p in sorted(Path('.').glob('world-807*.json')):
  parts=split(p);print(p,len(parts),sha(p.read_bytes()),sum(x.stat().st_size for x in parts))
