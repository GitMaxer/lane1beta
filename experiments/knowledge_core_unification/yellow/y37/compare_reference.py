"""Actual Y32/Y37 identical physics and original native modes."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("reference",type=Path);p.add_argument("candidate",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
root=Path(__file__).parent
def read(path,audit_dir):
 h=hashlib.sha256();physical=[];panels={};callbacks=[]
 for l in path.open("rb"):
  h.update(l);r=json.loads(l)
  if r["stage"]=="physical_receipt":physical.append(r["values"]["sha256"])
  elif r["stage"]=="panel":panels[r["tag"],r["key"]]=r
  elif r["stage"]=="actual_swr_callback":callbacks.append(r)
 v=json.loads((audit_dir/(path.stem+".audit.json")).read_text());assert v["raw_sha256"]==h.hexdigest() and v["status"].startswith("INDEPENDENT")
 return physical,panels,callbacks
P,A,C=read(a.reference,root.parent/"y32"/"evidence");Q,B,D=read(a.candidate,root/"evidence")
assert P==Q and len(P)==144 and C==D
fields=("actual","ranks","events","receipts","scoped","sidecar_after")
report={tag:{f:sum(v[f]==B[k][f]for k,v in A.items()if k[0]==tag)for f in fields}for tag in ("pre","post","fallback_all","scoped_apical","full_swr_ablation","stock_repeat")}
assert all(v==18 for x in report.values()for v in x.values())
out=dict(status="EXACT_Y37_Y32_REFERENCE_COMPARISON_PASS",physical_block_hashes=144,callbacks_exact=len(C),native_modes=report,execution_permitted=False)
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(out)
