"""Cross-owner baseline receipt agreement, not whole-owner identity claim."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("reference",type=Path);p.add_argument("candidate",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
root=Path(__file__).parent
def read(path,folder):
 h=hashlib.sha256();panels={}
 for l in path.open("rb"):
  h.update(l);d=json.loads(l)
  if d["stage"]=="panel"and d["tag"]in ("A","B"):panels[d["tag"],d["key"]]=d
 r=json.loads((folder/(path.stem+".audit.json")).read_text());assert r["raw_sha256"]==h.hexdigest() and r["status"].startswith("INDEPENDENT")
 return panels
A=read(a.reference,root.parent/"y36"/"evidence");B=read(a.candidate,root/"evidence")
assert set(A)==set(B)and len(A)==54
fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
report={f:sum(v[f]==B[k][f]for k,v in A.items())for f in fields}
out=dict(status="EXACT_BASELINE_NATIVE_READ_COMPARISON",pairs=len(A),equal=report,execution_permitted=False)
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(out)
