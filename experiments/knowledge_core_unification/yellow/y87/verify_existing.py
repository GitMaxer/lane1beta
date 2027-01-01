"""Lossless selected-run extraction from existing Y42 cohort.
Selected exact run SHA, not full-cohort audit. Never overwrite target.
"""
import argparse,base64,hashlib,json,os,struct,tempfile,zipfile
from pathlib import Path
import cohort_archive as c
def verify(src,name,reference):
 reference=Path(reference);c.req(reference.is_file()and type(name)is str and Path(name).name==name and name.endswith(".jsonl"),"existing safe selected reference")
 with zipfile.ZipFile(src,"r")as z,tempfile.TemporaryFile()as cat:
  names=z.namelist();c.req(len(names)==len(set(names))and len(names)<=c.MAX_RUNS*c.MAX_REFS+c.MAX_RUNS+2,"bounded ZIP inventory")
  c.req(z.getinfo("manifest.json").file_size<=32768,"bounded manifest");meta=json.loads(z.read("manifest.json"));runs=meta.get("runs")
  c.req(meta.get("format")==c.FORMAT and type(runs)is list and 0<len(runs)<=c.MAX_RUNS and 0<meta["catalog_rows"]<=len(runs)*c.MAX_ROWS and 0<=meta["unique_blobs"]<=len(runs)*c.MAX_REFS and type(meta["total_refs"])is int and 0<=meta["total_refs"]<=len(runs)*c.MAX_REFS,"valid cohort manifest")
  seen=set();selected=None
  for i,r in enumerate(runs):
   n=r["name"];c.req(type(n)is str and Path(n).name==n and n.endswith(".jsonl")and n not in seen,"safe unique run name");seen.add(n)
   c.req(c.valid_sha(r["raw_sha256"])and type(r["raw_bytes"])is int and 0<r["raw_bytes"]<=c.MAX_RAW and type(r["rows"])is int and 0<r["rows"]<=c.MAX_ROWS and type(r["refs"])is int and 0<=r["refs"]<=c.MAX_REFS and 0<=r["unique_blobs"]<=r["refs"]and z.getinfo(f"runs/{i}.index").file_size==4*r["rows"],"bounded run manifest/index")
   if n==name:selected=(i,r)
  c.req(selected is not None,"selected archive run exists")
  i,r=selected
  structural={"manifest.json","catalog.jsonl"}|{f"runs/{j}.index"for j in range(len(runs))}
  blobs=set(names)-structural;c.req(len(blobs)==meta["unique_blobs"]and all(n.startswith("blobs/")and c.valid_sha(n[6:])and 0<=z.getinfo(n).file_size<=c.MAX_BLOB for n in blobs),"bounded structural blob names")
  c.req(z.getinfo("catalog.jsonl").file_size<=sum(q["raw_bytes"]+128*q["refs"]for q in runs),"bounded catalog")
  raw_index=z.read(f"runs/{i}.index");index=[a[0]for a in struct.iter_unpack("<I",raw_index)]
  c.req(len(index)==r["rows"]and max(index)<meta["catalog_rows"],"exact selected row references")
  needed=set(index);offsets={};scan=0
  with z.open("catalog.jsonl")as f:
   for row,l in enumerate(c.lines(f)):
    c.req(row<meta["catalog_rows"],"catalog cap");obj=json.loads(l);c.req(c.canon(obj)==l,"canonical catalog row")
    if row in needed:offsets[row]=(cat.tell(),len(l));cat.write(l)
    scan+=1
  c.req(scan==meta["catalog_rows"]and set(offsets)==needed,"exact selected catalog inventory")
  rawsha=hashlib.sha256();rawbytes=refs=0;runblobs=set()
  def transform(v):
   nonlocal refs
   if type(v)is list:return [transform(x)for x in v]
   if type(v)is not dict:return v
   c.req(c.MARK not in v,"marker outside typed binary key")
   out={}
   for k,x in v.items():
    if k in c.KEYS and type(x)is dict and set(x)=={c.MARK,"size"}:
     h=x[c.MARK];size=x["size"];c.req(c.valid_sha(h)and type(size)is int and 0<=size<=c.MAX_BLOB,"bounded binary marker")
     member="blobs/"+h;c.req(z.getinfo(member).file_size==size,"exact blob size")
     b=z.read(member);c.req(c.sha(b)==h,"exact blob hash");refs+=1;c.req(refs<=r["refs"],"declared reference cap");runblobs.add(h);out[k]=base64.b64encode(b).decode()
    else:out[k]=transform(x)
   return out
  c.req(reference.stat().st_size==r["raw_bytes"],"existing raw size matches declared selected run")
  with reference.open("rb")as f:
   for row in index:
    off,size=offsets[row];cat.seek(off);l=c.canon(transform(json.loads(cat.read(size))))
    rawbytes+=len(l);c.req(rawbytes<=r["raw_bytes"],"declared selected raw byte cap");rawsha.update(l);c.req(f.read(len(l))==l,"existing raw exact byte comparison")
   c.req(not f.read(1),"no extra existing raw bytes")
  c.req(rawbytes==r["raw_bytes"]and rawsha.hexdigest()==r["raw_sha256"]and refs==r["refs"]and len(runblobs)==r["unique_blobs"],"exact entire selected run SHA/inventory")
  return dict(status="EXACT_EXISTING_RAW_VERIFIED",selected=name,raw_sha256=rawsha.hexdigest(),raw_bytes=rawbytes,rows=r["rows"],refs=refs,used_catalog_rows=len(offsets),total_catalog_rows=scan,full_cohort_validated=False,duplicate_raw_written=False)

def main():
 p=argparse.ArgumentParser();p.add_argument("src",type=Path);p.add_argument("name");p.add_argument("reference",type=Path);a=p.parse_args();print(json.dumps(verify(a.src,a.name,a.reference),sort_keys=True))
if __name__=="__main__":main()
