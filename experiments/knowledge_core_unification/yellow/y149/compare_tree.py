"""Owner digest localization; never excludes a field from full-state digest."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
def parse(path):
 H=hashlib.sha256();T={};R=[];t=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l)
  if d["stage"]=="owner_tree_probe":
   assert d["phase"]not in T and d["leaf_count"]==len(d["leaves"]);T[d["phase"]]=d
  elif d["stage"]=="terminal":t=d
  else:R.append(d)
 assert t["status"]=="COMPLETE_LOCALIZATION"and t["ticks"]==180 and set(T)=={"initial","wave1"}and t["owner"]==T["wave1"]["whole"]
 start=[d for d in R if d["stage"]=="start"];wave=[d for d in R if d["stage"]=="wave_anchor"]
 assert len(start)==len(wave)==1 and wave[0]["wave"]==1 and wave[0]["clock"]==180 and start[0]["owner"]==T["initial"]["whole"]and wave[0]["owner"]==T["wave1"]["whole"]
 return H.hexdigest(),T,R,t,start[0],wave[0]
def previous(manifest,receipt):
 a=list(selected(manifest,receipt,lambda d:d["stage"]=="start"or(d["stage"]=="wave_anchor"and d["wave"]==1)))
 assert len(a)==2;return a[0],a[1]
def compare(a,b,am,ar,bm,br):
 h,A,X,t,s,w=parse(a);j,B,Y,u,z,v=parse(b)
 assert t["seed"]==u["seed"]==3803 and t["arm"]=="stock"and u["arm"]=="stop_quarter"
 roots={}
 for phase in ("initial","wave1"):
  p,q=A[phase],B[phase];keys=set(p["leaves"])|set(q["leaves"]);dif=[dict(path=json.loads(k),stock=p["leaves"].get(k),quarter=q["leaves"].get(k))for k in sorted(keys)if p["leaves"].get(k)!=q["leaves"].get(k)]
  roots[phase]=dict(full_equal=p["whole"]==q["whole"],stock_sha=p["whole"],quarter_sha=q["whole"],top_equal={k:p["top"].get(k)==q["top"].get(k)for k in sorted(set(p["top"])|set(q["top"]))},different_paths=dif)
 assert roots["initial"]["full_equal"]== (not roots["initial"]["different_paths"])
 assert roots["wave1"]["full_equal"]== (not roots["wave1"]["different_paths"])
 # actual observed stage sequence/fields: explicit owner fields, arm and
 # any other differences listed, not silently discarded.
 assert len(X)==len(Y) and [d["stage"]for d in X]==[d["stage"]for d in Y]
 differences=Counter();examples={}
 for x,y in zip(X,Y):
  for k in set(x)|set(y):
   if x.get(k)!=y.get(k):
    key=x["stage"]+"."+k;differences[key]+=1
    if key not in examples:examples[key]=dict(stock_sha=hashlib.sha256(json.dumps(x.get(k),sort_keys=True,separators=(",",":")).encode()).hexdigest(),quarter_sha=hashlib.sha256(json.dumps(y.get(k),sort_keys=True,separators=(",",":")).encode()).hexdigest())
 old_start,old_wave=previous(am,ar);new_start,new_wave=previous(bm,br)
 return dict(status="EXACT_NATIVE_OWNER_DIGEST_LOCALIZATION",seed=t["seed"],stock_raw_sha256=h,quarter_raw_sha256=j,initial_owner_matches_prior=s["owner"]==old_start["owner"]and z["owner"]==new_start["owner"],stock_wave_owner_matches_prior=w["owner"]==old_wave["owner"],quarter_wave_owner_matches_prior=v["owner"]==new_wave["owner"],observed_rows=len(X),observed_field_differences=dict(differences),difference_examples=examples,projector_equal=w["projector_sha"]==v["projector_sha"]==old_wave["projector_sha"]==new_wave["projector_sha"],bank_equal=w["bank"]==v["bank"],sidecar_equal=w["sidecar"]==v["sidecar"],first_wave_ledger_equal=w["acquisitions"]==v["acquisitions"],runtime_tree=roots,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("stock",type=Path);p.add_argument("quarter",type=Path);p.add_argument("stock_manifest",type=Path);p.add_argument("stock_receipt",type=Path);p.add_argument("quarter_manifest",type=Path);p.add_argument("quarter_receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=compare(a.stock,a.quarter,a.stock_manifest,a.stock_receipt,a.quarter_manifest,a.quarter_receipt)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d["seed"],d["observed_field_differences"],{p:dict(full_equal=v["full_equal"],different_paths=len(v["different_paths"]),top_equal=v["top_equal"])for p,v in d["runtime_tree"].items()})
if __name__=="__main__":main()
