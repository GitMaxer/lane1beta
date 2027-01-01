"""Lossless large-run archive using bounded existing Y42/Y23 codecs.
No generic observer or existing codec cap widened. Segment at exact JSONL
boundaries only when larger than single-run bound. Verify before publication.
"""
import argparse,hashlib,json,os,tempfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y42"));sys.path.insert(0,str(ROOT/"y23"))
import cohort_archive as c
import archive_parts as parts
MAX_TOTAL=900*1024**2
def req(v,m):
 if not v:raise ValueError(m)
def sha_file(p):
 h=hashlib.sha256()
 with p.open("rb")as f:
  while b:=f.read(1024**2):h.update(b)
 return h.hexdigest()
def segment(raw,work,limit):
 size=raw.stat().st_size
 req(0<size<=MAX_TOTAL and 0<limit<=c.MAX_RAW,"bounded exact source bytes")
 if size<=limit:return [raw]
 paths=[];w=None;n=0
 try:
  with raw.open("rb")as f:
   for row in c.lines(f):
    req(len(row)<=limit,"single raw record outside segment limit")
    if w is None or n+len(row)>limit:
     if w is not None:w.close();w=None
     req(len(paths)<c.MAX_RUNS,"bounded number of segments")
     p=work/f"{raw.stem}.segment{len(paths):02d}.jsonl";w=p.open("xb");paths.append(p);n=0
    w.write(row);n+=len(row)
 finally:
  if w is not None:w.close()
 req(paths and sum(p.stat().st_size for p in paths)==size,"exact segment byte inventory")
 return paths
def verify_stream(raw,restored):
 h=hashlib.sha256();count=0
 with raw.open("rb")as original:
  for p in restored:
   with p.open("rb")as f:
    while b:=f.read(1024**2):
     req(original.read(len(b))==b,"exact original raw byte comparison");h.update(b);count+=len(b)
  req(not original.read(1),"no extra original raw bytes")
 return count,h.hexdigest()
def archive(raw,dest,limit=c.MAX_RAW):
 raw=Path(raw);dest=Path(dest);req(raw.is_file()and raw.suffix==".jsonl"and dest.is_dir(),"existing raw and output directory")
 base=raw.stem+".native";manifest=dest/(base+".parts.json");receipt=dest/(raw.stem+".archive.json")
 req(not manifest.exists()and not receipt.exists()and not list(dest.glob(base+".part[0-9][0-9]")),"no overwrite of published archive")
 with tempfile.TemporaryDirectory(dir=dest,prefix=".bounded-run-")as tmp:
  tmp=Path(tmp);segs=segment(raw,tmp,limit);zip1=tmp/"archive.zip";m=c.pack(segs,zip1)
  pm=tmp/manifest.name;parts.split(zip1,pm);zip2=tmp/"roundtrip.zip";parts.join(pm,zip2)
  req(sha_file(zip1)==sha_file(zip2),"exact packed ZIP hash")
  restored=tmp/"restore";restored.mkdir();c.unpack(zip2,restored)
  paths=[restored/p.name for p in segs];count,h=verify_stream(raw,paths)
  req(h==sha_file(raw)and count==raw.stat().st_size,"exact entire original raw SHA and bytes")
  meta=dict(status="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE",raw_name=raw.name,raw_sha256=h,raw_bytes=count,segment_limit=limit,segments=[dict(name=p.name,bytes=p.stat().st_size,sha256=sha_file(p))for p in segs],cohort_manifest=m,archive_manifest=manifest.name,execution_permitted=False)
  rf=tmp/receipt.name
  with rf.open("x")as f:json.dump(meta,f,indent=2,sort_keys=True);f.write("\n")
  names=[p["file"]for p in json.loads(pm.read_text())["parts"]]+[pm.name,rf.name]
  linked=[]
  try:
   for n in names:os.link(tmp/n,dest/n);linked.append(dest/n)
  except BaseException:
   for p in linked:p.unlink()
   raise
 return meta
def restore(manifest,receipt,dst):
 manifest=Path(manifest);receipt=Path(receipt);dst=Path(dst);m=json.loads(receipt.read_text())
 req(m["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and m["archive_manifest"]==manifest.name and not dst.exists()and dst.parent.is_dir(),"safe original destination")
 with tempfile.TemporaryDirectory(dir=dst.parent,prefix=".bounded-restore-")as tmp:
  tmp=Path(tmp);z=tmp/"archive.zip";parts.join(manifest,z);out=tmp/"runs";out.mkdir();c.unpack(z,out);f=tmp/"raw.jsonl";h=hashlib.sha256();total=0
  with f.open("xb")as w:
   for r in m["segments"]:
    name=r["name"];req(Path(name).name==name and name.endswith(".jsonl"),"safe verified segment name");q=out/name;req(q.stat().st_size==r["bytes"]and sha_file(q)==r["sha256"],"exact segment order and hash")
    with q.open("rb")as inp:
     while b:=inp.read(1024**2):h.update(b);total+=len(b);w.write(b)
  req(total==m["raw_bytes"]and h.hexdigest()==m["raw_sha256"],"exact reconstructed original raw SHA")
  os.link(f,dst)
 return dict(status="EXACT_BOUNDED_ORIGINAL_RAW_RESTORED",raw_sha256=h.hexdigest(),raw_bytes=total)
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest="action",required=True);a=sub.add_parser("pack");a.add_argument("raw",type=Path);a.add_argument("dest",type=Path);a.add_argument("--segment-limit",type=int,default=c.MAX_RAW);b=sub.add_parser("restore");b.add_argument("manifest",type=Path);b.add_argument("receipt",type=Path);b.add_argument("dst",type=Path);x=p.parse_args()
 print(json.dumps(archive(x.raw,x.dest,x.segment_limit)if x.action=="pack"else restore(x.manifest,x.receipt,x.dst),sort_keys=True))
if __name__=="__main__":main()
