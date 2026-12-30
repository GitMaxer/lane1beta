"""Publish an audited matched cohort with one verified bounded split ZIP.
No native policy change; existing Y91 per-original restore receipt compatible.
"""
import argparse,json,os,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for v in ("y91","y42","y23","y118"):sys.path.insert(0,str(ROOT/v))
import cohort_archive as c
import archive_parts as parts
from archive_run import sha_file,verify_stream
from segmented_zip import VerifiedParts
MAX_TOTAL=1800*1024**2
PROTOCOLS={
 "y116":(("forecast","INDEPENDENT_Y116_WAKE_FORECAST_PASS"),("physio","INDEPENDENT_Y116_PHYSIOLOGY_PASS")),
 "y117":(("chain","INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS"),("receipts","INDEPENDENT_Y117_FULL_REHEARSAL_AUDIT_PASS")),
}
def req(value,message):
 if not value:raise ValueError(message)
def publish(protocol,raws,dest,stem):
 dest=Path(dest);raws=[Path(p)for p in raws]
 req(protocol in PROTOCOLS and dest.is_dir(),"known qualified protocol and evidence directory")
 req(2<=len(raws)<=c.MAX_RUNS and len({p.name for p in raws})==len(raws) and all(p.is_file()and p.suffix==".jsonl"and 0<p.stat().st_size<=c.MAX_RAW for p in raws),"bounded unique originals")
 req(sum(p.stat().st_size for p in raws)<=MAX_TOTAL,"bounded combined original size")
 req(stem and Path(stem).name==stem and all(x.isalnum()or x in "-_"for x in stem),"safe cohort prefix")
 name=stem+".native.parts.json";group=stem+".cohort-archive.json"
 receipts=[p.stem+".archive.json"for p in raws]
 req(not any((dest/n).exists()for n in [name,group,*receipts])and not list(dest.glob(stem+".native.part[0-9][0-9]")),"no overwrite of cohort or individual receipt")
 audits={}
 for p in raws:
  h=sha_file(p)
  for suffix,status in PROTOCOLS[protocol]:
   af=dest/(p.stem+"."+suffix+".json");a=json.loads(af.read_text())
   req(a["status"]==status and a["raw_sha256"]==h and a["execution_permitted"] is False,"exact independent actual audit required")
   audits.setdefault(p.name,[]).append(dict(file=af.name,sha256=sha_file(af),status=status))
 with tempfile.TemporaryDirectory(dir=dest,prefix=".matched-cohort-")as tmp:
  tmp=Path(tmp);z=tmp/"cohort.zip";meta=c.pack(raws,z);pm=tmp/name;parts.split(z,pm)
  pmeta=json.loads(pm.read_text());req(sha_file(z)==pmeta["packed_sha256"]and z.stat().st_size==pmeta["packed_size"],"exact packed identity before direct verify")
  z.unlink();out=tmp/"restore";out.mkdir()
  with VerifiedParts(pm)as stream:restored=c.unpack(stream,out)
  req(meta==restored,"exact original cohort inventory")
  run_receipts=[]
  for p,r in zip(raws,meta["runs"]):
   size,h=verify_stream(p,[out/p.name])
   req(size==p.stat().st_size==r["raw_bytes"]and h==sha_file(p)==r["raw_sha256"],"exact entire original stream")
   entry=dict(status="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE",raw_name=p.name,raw_sha256=h,raw_bytes=size,segment_limit=c.MAX_RAW,segments=[dict(name=p.name,bytes=size,sha256=h)],cohort_manifest=meta,archive_manifest=name,execution_permitted=False)
   rn=p.stem+".archive.json";(tmp/rn).write_text(json.dumps(entry,indent=2,sort_keys=True)+"\n")
   run_receipts.append(dict(receipt=rn,raw_name=p.name,raw_bytes=size,raw_sha256=h,independent_audits=audits[p.name]))
  report=dict(status="EXACT_AUDITED_MATCHED_COHORT_ARCHIVE",protocol=protocol,manifest=name,packed_bytes=pmeta["packed_size"],packed_sha256=pmeta["packed_sha256"],total_raw_bytes=sum(r["raw_bytes"]for r in run_receipts),run_receipts=run_receipts,cohort_manifest=meta,joined_zip_materialized=False,execution_permitted=False)
  (tmp/group).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
  names=[p["file"]for p in pmeta["parts"]]+[name,*receipts,group];linked=[]
  try:
   for n in names:os.link(tmp/n,dest/n);linked.append(dest/n)
  except BaseException:
   for p in linked:p.unlink()
   raise
 return report
def main():
 p=argparse.ArgumentParser();p.add_argument("protocol",choices=PROTOCOLS);p.add_argument("dest",type=Path);p.add_argument("stem");p.add_argument("raw",nargs="+",type=Path);a=p.parse_args()
 print(json.dumps(publish(a.protocol,a.raw,a.dest,a.stem),sort_keys=True))
if __name__=="__main__":main()
