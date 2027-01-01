"""Verify an existing raw against the original single receipt archive.
No output copy, no deletion, exact whole archive use and raw byte proof.
"""
import argparse,base64,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import receipt_archive as c
def verify(src,raw):
 raw=Path(raw);c.req(raw.is_file(),"existing raw")
 raw_sha=hashlib.sha256();counts=dict(rows=0,raw_bytes=0,refs=0);seen=set()
 with zipfile.ZipFile(src,"r")as z,raw.open("rb")as original:
  names=z.namelist();c.req(len(names)==len(set(names))and len(names)<=c.MAX_REFS+2,"bounded unique ZIP inventory")
  c.req(z.getinfo("manifest.json").file_size<=4096 and z.getinfo("rows.jsonl").file_size<=c.MAX_RAW,"bounded record manifest")
  meta=json.loads(z.read("manifest.json"));c.req(meta.get("format")==c.FORMAT and type(meta["raw_bytes"])is int and 0<meta["raw_bytes"]<=c.MAX_RAW and raw.stat().st_size==meta["raw_bytes"] and type(meta["rows"])is int and 0<meta["rows"]<=c.MAX_ROWS and type(meta["refs"])is int and 0<=meta["refs"]<=c.MAX_REFS and type(meta["unique_blobs"])is int and 0<=meta["unique_blobs"]<=c.MAX_REFS,"valid manifest, existing size and caps")
  def transform(v):
   if type(v)is list:return [transform(x)for x in v]
   if type(v)is not dict:return v
   c.req(c.MARK not in v,"marker outside typed binary key")
   out={}
   for k,x in v.items():
    if k in c.KEYS and type(x)is dict and set(x)=={c.MARK,"size"}:
     h=x[c.MARK];size=x["size"];c.req(type(h)is str and len(h)==64 and all(t in "0123456789abcdef"for t in h)and type(size)is int and 0<=size<=c.MAX_BLOB,"bounded marker")
     name="blobs/"+h;c.req(z.getinfo(name).file_size==size,"blob size");b=z.read(name);c.req(c.sha(b)==h,"exact blob digest");out[k]=base64.b64encode(b).decode();counts["refs"]+=1;seen.add(h);c.req(counts["refs"]<=c.MAX_REFS,"reference cap")
    else:out[k]=transform(x)
   return out
  with z.open("rows.jsonl")as f:
   for l in f:
    obj=json.loads(l);c.req(c.canon(obj)==l,"canonical archive row")
    line=c.canon(transform(obj));counts["rows"]+=1;counts["raw_bytes"]+=len(line);c.req(counts["rows"]<=meta["rows"]and counts["raw_bytes"]<=meta["raw_bytes"],"declared raw cap")
    raw_sha.update(line);c.req(original.read(len(line))==line,"exact existing raw bytes")
  c.req(not original.read(1)and all(meta[k]==v for k,v in counts.items())and meta["unique_blobs"]==len(seen)and meta["raw_sha256"]==raw_sha.hexdigest(),"complete exact original raw SHA")
  c.req(set(names)=={"manifest.json","rows.jsonl"}|{"blobs/"+h for h in seen},"all original archive members used")
 return dict(status="EXACT_EXISTING_LEGACY_RAW_VERIFIED",raw_name=raw.name,raw_sha256=raw_sha.hexdigest(),raw_bytes=counts["raw_bytes"],rows=counts["rows"],refs=counts["refs"],full_archive_validated=True,duplicate_raw_written=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("raw",type=Path);a=p.parse_args();print(json.dumps(verify(a.archive,a.raw),sort_keys=True))
if __name__=="__main__":main()
