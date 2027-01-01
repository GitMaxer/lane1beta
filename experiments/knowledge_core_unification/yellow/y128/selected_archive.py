"""Bounded original-order selected actual row reconstruction from exact archive."""
import base64,hashlib,json,struct,zipfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y118"),str(ROOT/"y42")]
from segmented_zip import VerifiedParts
import cohort_archive as c
MAX_SELECTED=10000;MAX_SELECTED_CATALOG=256*1024**2
def req(v,m):
 if not v:raise ValueError(m)
def selected(manifest,receipt,predicate):
 manifest=Path(manifest);receipt=Path(receipt);r=json.loads(receipt.read_text())
 req(r["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and r["archive_manifest"]==manifest.name and r["execution_permitted"]is False and c.valid_sha(r["raw_sha256"]),"prior exact original receipt")
 with VerifiedParts(manifest)as parts,zipfile.ZipFile(parts,"r")as z:
  names=z.namelist();req(len(names)==len(set(names))and len(names)<=c.MAX_RUNS*c.MAX_REFS+c.MAX_RUNS+2,"bounded archive inventory")
  req(z.getinfo("manifest.json").file_size<=32768,"bounded cohort manifest")
  m=json.loads(z.read("manifest.json"));req(m==r["cohort_manifest"]and m["format"]==c.FORMAT and 0<len(m["runs"])<=c.MAX_RUNS,"exact prior verified cohort manifest")
  segments=r["segments"];req(type(segments)is list and 0<len(segments)<=c.MAX_RUNS and len({p["name"]for p in segments})==len(segments)and sum(p["bytes"]for p in segments)==r["raw_bytes"],"prior ordered original segments")
  indices=[];seen=set()
  for p in segments:
   name=p["name"];req(Path(name).name==name and name.endswith(".jsonl")and c.valid_sha(p["sha256"]),"safe segment identity")
   found=[(i,q)for i,q in enumerate(m["runs"])if q["name"]==name]
   req(len(found)==1,"one original segment index")
   i,q=found[0];req(q["raw_bytes"]==p["bytes"]and q["raw_sha256"]==p["sha256"]and 0<q["rows"]<=c.MAX_ROWS and z.getinfo(f"runs/{i}.index").file_size==4*q["rows"],"exact selected segment inventory")
   for (k,)in struct.iter_unpack("<I",z.read(f"runs/{i}.index")):
    req(k<m["catalog_rows"],"exact ordered index bounds");indices.append(k);seen.add(k)
  req(0<len(indices)<=c.MAX_RUNS*c.MAX_ROWS and 0<m["catalog_rows"]<=len(m["runs"])*c.MAX_ROWS,"bounded original row count")
  catalog={};size=0;n=0
  with z.open("catalog.jsonl")as f:
   for j,l in enumerate(c.lines(f)):
    n+=1;req(j<m["catalog_rows"],"exact catalog row bounds")
    if j not in seen:continue
    q=json.loads(l);req(c.canon(q)==l,"canonical indexed row")
    if predicate(q):
     size+=len(l);req(len(catalog)<MAX_SELECTED and size<=MAX_SELECTED_CATALOG,"bounded selected catalog rows")
     catalog[j]=q
  req(n==m["catalog_rows"],"exact catalog inventory")
  matches=sum(k in catalog for k in indices);req(0<matches<=MAX_SELECTED,"bounded requested row occurrences")
  def decode(v):
   if type(v)is list:return [decode(x)for x in v]
   if type(v)is not dict:return v
   req(c.MARK not in v,"marker outside typed binary key")
   out={}
   for k,x in v.items():
    if k in c.KEYS and type(x)is dict and set(x)=={c.MARK,"size"}:
     h=x[c.MARK];n=x["size"];req(c.valid_sha(h)and type(n)is int and 0<=n<=c.MAX_BLOB,"bounded selected blob")
     member="blobs/"+h;req(z.getinfo(member).file_size==n,"selected blob size")
     b=z.read(member);req(c.sha(b)==h,"exact selected blob hash");out[k]=base64.b64encode(b).decode()
    else:out[k]=decode(x)
   return out
  for i in indices:
   if i in catalog:yield decode(catalog[i])
