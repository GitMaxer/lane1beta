"""Bounded deterministic research index, no archive execution or external paths."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]
HEX=re.compile(r"^[0-9a-f]{64}$")
LINE=re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
def sha(p):
 with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def git(repo,*args):
 return subprocess.check_output(["git","-C",str(repo),*args]).decode().strip()
def path_safe(base,rel):
 p=Path(rel)
 if p.is_absolute()or any(x==".."for x in p.parts):return None
 q=base/p
 if any(v.is_symlink()for v in [q,*q.parents]if v!=base.parent)or not q.is_file():return None
 if not q.resolve().is_relative_to(base.resolve()):return None
 return q
def phase_relative(n,path):
 p=Path(path)
 if p.is_absolute()or any(x==".."for x in p.parts):return None
 canonical=p.as_posix()
 for known in (f"experiments/knowledge_core_unification/yellow/y{n}/",f"yellow/y{n}/",f"y{n}/"):
  if canonical.startswith(known):return canonical[len(known):]
 return canonical
def collect(root,tracked,start,end,max_file=8<<20):
 out=[];unique={};archive_receipts=0;chain_pass=0;verified=0;skipped=0;errors=[]
 for n in range(start,end+1):
  folder=root/f"y{n}"
  if not folder.is_dir()or folder.is_symlink():continue
  prefix=f"y{n}/";files=sorted(p[len(prefix):]for p in tracked if p.startswith(prefix))
  docs=[];chains=[];archives=[]
  for f in files:
   q=path_safe(folder,f)
   if q is None:continue
   if q.parent==folder and q.suffix==".md"and q.name.startswith(("PLAN","REPORT","RESEARCH","DESIGN","NEXT")):
    if q.stat().st_size<=max_file:docs.append(dict(path=f,sha256=sha(q),bytes=q.stat().st_size))
   if (f.endswith(".archive.json")or f.endswith(".chain.json"))and q.stat().st_size<=max_file:
    try:v=json.loads(q.read_text())
    except (UnicodeDecodeError,json.JSONDecodeError):continue
    status=v.get("status");raw=v.get("raw_sha256")
    if f.endswith(".archive.json")and status=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and type(raw)is str and HEX.fullmatch(raw)and type(v.get("raw_bytes"))is int and v["raw_bytes"]>0:
     archives.append(dict(path=f,raw_sha256=raw,raw_bytes=v["raw_bytes"],status=status));archive_receipts+=1
     if raw in unique and unique[raw]!=v["raw_bytes"]:errors.append(dict(phase=n,path=f,reason="conflicting raw SHA length"))
     unique[raw]=v["raw_bytes"]
    elif f.endswith(".chain.json")and type(status)is str and status.startswith("INDEPENDENT_")and status.endswith("_PASS"):
     chains.append(dict(path=f,status=status,raw_sha256=raw));chain_pass+=1
  manifest=folder/"SHA256SUMS";audit=[]
  if prefix+"SHA256SUMS"in tracked and path_safe(folder,"SHA256SUMS")and manifest.stat().st_size<=max_file:
   for rawline in manifest.read_text(errors="replace").splitlines():
    if not rawline:continue
    m=LINE.fullmatch(rawline)
    if not m:audit.append(dict(path=None,reason="noncanonical manifest line"));continue
    expected,path=m.groups();relative=phase_relative(n,path);p=path_safe(folder,relative)if relative else None
    if p is None or prefix+relative not in tracked:audit.append(dict(path=path,reason="missing, unsafe, or untracked manifest path"));continue
    if p.stat().st_size>max_file:skipped+=1;continue
    h=sha(p)
    if h!=expected:audit.append(dict(path=path,reason="SHA256 mismatch",expected=expected,actual=h))
    else:verified+=1
  if audit:errors.extend(dict(phase=n,**q)for q in audit)
  out.append(dict(phase=n,tracked_files=len(files),documents=docs,independent_chain_artifacts=chains,exact_archive_receipts=archives,manifest_findings=audit))
 return dict(start=start,end=end,phase_directories=len(out),verified_bounded_manifest_entries=verified,deferred_large_manifest_entries=skipped,manifest_findings=errors,independent_chain_artifacts=chain_pass,exact_archive_receipts=archive_receipts,unique_exact_raw_streams=len(unique),unique_exact_raw_bytes=sum(unique.values()),phases=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=DEFAULT);p.add_argument("--start",type=int,default=25);p.add_argument("--end",type=int,required=True);p.add_argument("--max-hash-bytes",type=int,default=8<<20);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 root=a.root.resolve();repo=Path(git(root,"rev-parse","--show-toplevel"));head=git(repo,"rev-parse","HEAD");rel=root.relative_to(repo).as_posix()+"/"
 raw=subprocess.check_output(["git","-C",str(repo),"ls-files","-z","--",rel]).decode().split("\x00");tracked={x[len(rel):]for x in raw if x.startswith(rel)}
 if not 1<=a.start<=a.end<=9999 or not 1<=a.max_hash_bytes<=64<<20:raise ValueError("bounded index scope")
 result=collect(root,tracked,a.start,a.end,a.max_hash_bytes);result["git_head"]=head;result["max_hash_bytes"]=a.max_hash_bytes
 with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v for k,v in result.items()if k not in("phases","manifest_findings")})
 print("manifest findings",len(result["manifest_findings"]))
 for v in result["manifest_findings"][:100]:print(v)
if __name__=="__main__":main()
