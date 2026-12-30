"""Cross-arm native receipt comparison; not whole-owner equality claim."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("frame",type=Path);p.add_argument("reuse",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent
def read(f):
 h=hashlib.sha256();panels={};waves=[];term=None
 for l in f.open("rb"):
  h.update(l);r=json.loads(l)
  if r["stage"]=="panel":
   for x in r["scoped"]:
    if x["stage"]=="relation_cleanup":x["event_leaf"]["binding"]="normalized"
   panels[r["tag"],r["key"]]=r
  elif r["stage"]=="wave_anchor":waves.append(r)
  elif r["stage"]=="terminal":term=r
 audit=json.loads((root/"evidence"/(f.stem+".audit.json")).read_text());assert audit["raw_sha256"]==h.hexdigest() and audit["status"]=="INDEPENDENT_Y34_AUDIT_PASS"
 return panels,waves,term,audit
A,aw,at,aa=read(a.frame);B,bw,bt,ba=read(a.reuse);assert set(A)==set(B)and at["seed"]==bt["seed"]and at["waves_per_phase"]==bt["waves_per_phase"]and at["descriptor_digest"]==bt["descriptor_digest"]
fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
def compare(keys):
 return dict(n=len(keys),equal={f:sum(A[k][f]==B[k][f]for k in keys)for f in fields},same_decision_ids=sum(A[k]["actual"]["decision_ids"]==B[k]["actual"]["decision_ids"]for k in keys),score_hash_equal=sum([x["score_f32_sha256"]for x in A[k]["ranks"]]==[x["score_f32_sha256"]for x in B[k]["ranks"]]for k in keys))
early=[k for k in A if k[0] in ("stock-initial","phase-1","phase-2","phase-3","phase-4","future-1","future-2","future-3")]
future=[k for k in A if k[0]=="future-4"]
new=[k for k in A if k[0]=="phase-5"and int(k[1].split("-")[1])>=8];old=[k for k in A if k[0]=="phase-5"and int(k[1].split("-")[1])<8]
early_stats=compare(early);assert all(early_stats["equal"][f]==len(early)for f in ("actual","ranks","events","receipts","scoped","sidecar_after"))
wave_diff=[dict(wave=x["wave"],different_keys=[k for k in x if x[k]!=y[k]])for x,y in zip(aw,bw)]
out=dict(status="EXACT_EARLY_NATIVE_RECEIPT_PARITY_NOT_WHOLE_OWNER",seed=at["seed"],waves=at["waves_per_phase"],early=early_stats,future_unacquired_extra=compare(future),phase5_extra=compare(new),phase5_prior=compare(old),whole_owner_wave_differences=wave_diff,frame_geometry=dict(same_anchor_abs_max=aa["same_anchor_abs_max"],cross_anchor_abs_max=aa["cross_anchor_abs_max"]),reuse_geometry=dict(same_anchor_abs_max=ba["same_anchor_abs_max"],cross_anchor_abs_max=ba["cross_anchor_abs_max"]),final_exact_frame=at["final_exact"],final_exact_reuse=bt["final_exact"],execution_permitted=False)
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(out)
