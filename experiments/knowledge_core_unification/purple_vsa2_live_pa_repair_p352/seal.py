"""Lossless canonical splitting of native receipt result JSON; no snapshots."""
import json,sys,hashlib
from pathlib import Path
canonical=lambda v:json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
digest=lambda b:hashlib.sha256(b).hexdigest()
def seal(src,dst):
 raw=Path(src).read_bytes();obj=json.loads(raw);dst=Path(dst);dst.mkdir(exist_ok=True,parents=True)
 stem=Path(src).stem;result=obj["result"];parts={}
 def write(name,x):
  f=dst/f"{stem}-{name}.json";b=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode();f.write_bytes(b);parts[name]=dict(file=f.name,sha256=digest(b));return f
 meta={k:v for k,v in obj.items()if k!="result"}
 scalar={k:v for k,v in result.items()if k not in ("records","credit","evaluations","first","second")}
 write("summary",dict(meta=meta,result=scalar))
 for k in ("records","credit"):
  if k in result:
   for i in range(0,len(result[k]),16):write(f"{k}-{i//16:02d}",result[k][i:i+16])
 for k,tag in (("evaluations","eval"),("first","first"),("second","second")):
  for i,e in enumerate(result.get(k,[])):
   write(f"{tag}-{i:02d}",{a:v for a,v in e.items()if a!="groups"})
   for group,rows in e["groups"].items():write(f"{tag}-{i:02d}-{group}",rows)
 # Reconstruct from published-format parts and compare canonical bytes.
 def read(name):return json.loads((dst/parts[name]["file"]).read_bytes())
 summ=read("summary");r=summ["result"];rebuilt=dict(summ["meta"],result=r)
 for k in ("records","credit"):
  if k in result:r[k]=[x for name in sorted(parts)if name.startswith(k+"-")for x in read(name)]
 for k,tag in (("evaluations","eval"),("first","first"),("second","second")):
  if k in result:
   r[k]=[]
   for i,e in enumerate(result[k]):
    name=f"{tag}-{i:02d}";row=read(name);row["groups"]={g:read(name+"-"+g)for g in e["groups"]};r[k].append(row)
 assert canonical(rebuilt)==canonical(obj)
 (dst/f"{stem}-MANIFEST.json").write_text(json.dumps(dict(original_sha=digest(raw),canonical_sha=digest(canonical(obj)),parts=parts),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":seal(sys.argv[1],sys.argv[2])
