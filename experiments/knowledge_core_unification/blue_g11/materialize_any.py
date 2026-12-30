"""Materialize previously independently audited G11 raw into <=2 MiB XZ parts."""
import argparse,hashlib,json,lzma
from pathlib import Path
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("manifest",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
 m=json.loads(a.manifest.read_text())
 r=a.raw.read_bytes()
 assert len(r)==m["raw_bytes"] and sha(r)==m["raw_sha256"] and len(r.splitlines())==m["raw_lines"]
 z=lzma.compress(r,format=lzma.FORMAT_XZ,preset=3)
 assert len(z)==m["compressed_bytes"] and sha(z)==m["compressed_sha256"] and lzma.decompress(z)==r
 chunks=[z[i:i+m["part_max_bytes"]]for i in range(0,len(z),m["part_max_bytes"])]
 assert len(chunks)==len(m["parts"])
 a.out.mkdir(parents=True,exist_ok=True)
 for i,(b,e) in enumerate(zip(chunks,m["parts"])):
  name=f"{m['seed']}.raw.jsonl.xz.part{i:02d}"
  assert e["name"]==name and len(b)==e["bytes"] and sha(b)==e["sha256"]
  p=a.out/name
  if p.exists():assert p.read_bytes()==b
  else:
   with p.open("xb")as f:f.write(b)
 assert sha(b"".join((a.out/e["name"]).read_bytes()for e in m["parts"]))==m["compressed_sha256"]
 print("Verified",len(chunks),"parts,",len(z),"compressed bytes;",sha(r))
if __name__=="__main__":main()
