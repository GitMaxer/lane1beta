"""Optional explicit preparation of publicly pinned Lane1beta research source.
No execution of downloaded scripts. Exact member verification before staging.
"""
from pathlib import Path, PurePosixPath
import argparse,hashlib,json,urllib.request,zipfile,tempfile,shutil
ROOT=Path(__file__).resolve().parent
PINS=json.loads((ROOT/"SOURCE_PINS.json").read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(root):
 for n,v in PINS.items():
  for p,h in v["files"].items():
   path=root/n/p
   if path.is_symlink()or not path.is_file()or sha(path.read_bytes())!=h:raise ValueError("unverified source: "+n+"/"+p)
  print(n,v["commit"],len(v["files"]),"verified")
def prepare(root):
 root.mkdir(parents=True,exist_ok=True)
 for n,v in PINS.items():
  dest=root/n
  if dest.exists():
   for p,h in v["files"].items():
    if not (dest/p).is_file()or (dest/p).is_symlink()or sha((dest/p).read_bytes())!=h:raise ValueError("existing source mismatch")
   continue
  with tempfile.TemporaryDirectory(dir=root)as tmp:
   d=Path(tmp);z=d/"repo.zip";stage=d/"files";stage.mkdir()
   url="https://codeload.github.com/GitMaxer/lane1beta/zip/"+v["commit"]
   with urllib.request.urlopen(url,timeout=120)as r,z.open("wb")as f:
    total=0
    while b:=r.read(1<<20):
     total+=len(b)
     if total>128*1024**2:raise ValueError("source archive cap")
     f.write(b)
   if sha(z.read_bytes())!=v["archive_sha256"]:raise ValueError("source archive changed")
   seen=set();expanded=0
   with zipfile.ZipFile(z)as zipf:
    for m in zipf.infolist():
     if m.is_dir():continue
     member=PurePosixPath(m.filename)
     if member.is_absolute()or ".."in member.parts:raise ValueError("unsafe archive member")
     p=PurePosixPath(*member.parts[1:]).as_posix()
     extract=n=="main" or (n in ("zano","zano13") and p.startswith("experiments/relational_fiber/")) or (n=="frontier" and p.startswith(("tools/probes/frontier","reports/research/frontier0334/","reports/research/frontier0333/","tests/test_frontier_")))
     if not extract:continue
     expanded+=m.file_size
     if expanded>256*1024**2:raise ValueError("expanded source cap")
     b=zipf.read(m)
     if p in v["files"]:
      if p in seen or sha(b)!=v["files"][p]:raise ValueError("duplicate or mismatched source member")
      seen.add(p)
     q=stage/p;q.parent.mkdir(parents=True,exist_ok=True)
     if q.exists():raise ValueError("duplicate member")
     q.write_bytes(b)
   if seen!=set(v["files"]):raise ValueError("incomplete source archive")
   stage.rename(dest)
 verify(root)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--source",type=Path,default=ROOT/"source");p.add_argument("--download",action="store_true");a=p.parse_args()
 if a.download:prepare(a.source)
 else:verify(a.source)
