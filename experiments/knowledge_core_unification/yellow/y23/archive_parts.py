"""Lossless bounded parts for large receipt packs (no LFS dependency)."""
import argparse,hashlib,json
from pathlib import Path
LIMIT=42*1024**2
def digest(p):
    h=hashlib.sha256()
    with p.open("rb")as f:
        while b:=f.read(1024**2):h.update(b)
    return h.hexdigest()
def split(pack,manifest):
    parts=[];base=manifest.name.removesuffix(".parts.json")
    with pack.open("rb")as f:
        i=0
        while data:=f.read(LIMIT):
            p=manifest.parent/f"{base}.part{i:02d}"
            with p.open("xb")as o:o.write(data)
            parts.append(dict(file=p.name,size=len(data),sha256=hashlib.sha256(data).hexdigest()));i+=1
    assert parts and sum(r["size"]for r in parts)==pack.stat().st_size
    with manifest.open("x")as f:json.dump(dict(format="y23-native-zip-parts-v1",packed_size=pack.stat().st_size,packed_sha256=digest(pack),parts=parts),f,indent=2,sort_keys=True);f.write("\n")
def join(manifest,output):
    r=json.loads(manifest.read_text());assert r["format"]=="y23-native-zip-parts-v1"
    with output.open("xb")as out:
        for i,p in enumerate(r["parts"]):
            assert p["file"]==manifest.name.removesuffix(".parts.json")+f".part{i:02d}" and 0<p["size"]<=LIMIT
            f=manifest.parent/p["file"];assert f.stat().st_size==p["size"]and digest(f)==p["sha256"]
            with f.open("rb")as q:
                while b:=q.read(1024**2):out.write(b)
    assert output.stat().st_size==r["packed_size"]and digest(output)==r["packed_sha256"]
def main():
    p=argparse.ArgumentParser();p.add_argument("op",choices=("split","join"));p.add_argument("first",type=Path);p.add_argument("second",type=Path);a=p.parse_args()
    (split if a.op=="split"else join)(a.first,a.second)
if __name__=="__main__":main()
