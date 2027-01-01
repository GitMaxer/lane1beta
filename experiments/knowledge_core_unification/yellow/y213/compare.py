"""Qualified actual source schedule and local dose contrasts."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y128"))
from selected_archive import selected
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def want(q):
 return q["stage"]in("terminal","selection","current_global_snapshot","comparison_anchor","projector_chain_anchor","paired_source_probe")or(q["stage"]=="panel"and q["tag"]in("A","B","training_probe-2","training_probe-pair-pre","rehearsal"))
def collect(folder,stem,seed):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");r=json.loads(rec.read_text());proof=json.loads(Path(str(b)+".chain.json").read_text())
 assert r["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and proof["raw_sha256"]==r["raw_sha256"]and proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y195_RECOVERED_CHAIN_PASS")
 P={};t=None;sel=None;G=None;C={};R={};A=None
 for d in selected(man,rec,want):
  st=d["stage"]
  if st=="panel":
   k=(d["tag"],d["key"]);assert k not in P
   P[k]=dict(exact=bool(d["exact"]),EOS=bool(d["actual"]["learned_eos"]),fields={f:sh(d[f])for f in FIELDS},owner=d["owner_after"])
  elif st=="terminal":t=d
  elif st=="selection":sel=d
  elif st=="current_global_snapshot":G=d
  elif st=="comparison_anchor":C[d["label"]]=d
  elif st=="projector_chain_anchor":A=d
  elif st=="paired_source_probe"and d["phase"]=="pre":
   assert d["authority"] and d["source"]not in R;R[d["source"]]={k:sh(v)for k,v in d.items()if k!="owner"}
 assert t["status"]=="COMPLETE"and t["seed"]==seed and len(P)==162 and sel and A and len(R)==36 and t["train_ticks"]==1200 and t.get("physical_ticks",t["train_ticks"])==1200 and t["chosen"]==sel["chosen"]
 return dict(P=P,t=t,selected=sel["chosen"],global_ref=G,anchors=C,R=R,W0=A["weight_sha"],raw=r["raw_sha256"])
def compare(D):
 S=next(iter(D.values()));P=S["P"];pre=[k for k in P if k[0]!="rehearsal"];assert len(pre)==126
 for r in D.values():
  assert r["W0"]==S["W0"]and r["R"]==S["R"] and set(r["P"])==set(P)and all(r["P"][k]["fields"]==P[k]["fields"]for k in pre)
 base={k for(ph,k),d in P.items()if ph=="B"and d["exact"]}
 sets={k:{p for(ph,p),d in r["P"].items()if ph=="rehearsal"and d["exact"]}for k,r in D.items()}
 return dict(raw_hashes={k:r["raw"]for k,r in D.items()},W0=S["W0"],B=len(base),counts={k:len(v)for k,v in sets.items()},retained={k:len(v&base)for k,v in sets.items()},recovered={k:len(v-base)for k,v in sets.items()},natural_EOS={k:sum(d["EOS"]for(ph,_),d in r["P"].items()if ph=="rehearsal")for k,r in D.items()},owner_match={k:sum(r["P"][p]["owner"]==P[p]["owner"]for p in pre)for k,r in D.items()},same126_observables_and_36_paired_nonowner=True,case_sets={k:sorted(v)for k,v in sets.items()},execution_permitted=False)
def recovered(seed):
 D={"stock":collect("y108",f"{seed}-stock",seed),"sorted":collect("y151",f"{seed}-historical_sorted",seed),"recovered":collect("y195",f"{seed}-historical_sorted_recovered",seed)}
 assert D["sorted"]["selected"]==D["recovered"]["selected"]and set(D["stock"]["selected"])==set(D["sorted"]["selected"])
 A=D["sorted"]["anchors"];B=D["recovered"]["anchors"];assert set(A)==set(B)=={"initial","predose",*(f"wave{i}"for i in range(1,7))}
 anchor={}
 for k in A:
  a,b=A[k],B[k];assert a["schema"]==b["schema"]=="Y152_EXPLICIT_WALL_CLOCK_COMPARISON_ONLY"and a["clock"]==b["clock"]and a["omitted_path_sha"]==b["omitted_path_sha"]and a["timestamp_count"]==b["timestamp_count"]
  anchor[k]=dict(full_equal=a["full_sha"]==b["full_sha"],timestamp_only_equal=a["comparison_sha"]==b["comparison_sha"],timestamp_equal=a["timestamp_sha"]==b["timestamp_sha"])
 assert anchor["initial"]["full_equal"]and all(v["timestamp_only_equal"]for v in anchor.values())
 assert D["sorted"]["global_ref"]["source_feature_sha"]==D["recovered"]["global_ref"]["source_feature_sha"]and D["sorted"]["global_ref"]["optimum"]==D["recovered"]["global_ref"]["optimum"]
 r=compare(D);S={k:set(v)for k,v in r["case_sets"].items()}
 proof=json.loads((ROOT/"y195/evidence"/f"{seed}-historical_sorted_recovered.chain.json").read_text());assert proof["status"]=="INDEPENDENT_Y195_RECOVERED_CHAIN_PASS"and proof["raw_sha256"]==D["recovered"]["raw"]and proof["actual_floor_losses"]==proof["actual_positive_margin_crossings"]==0
 r.update(status="EXACT_Y213_MATCHED_NATIVE_EARNED_RECOVERY",seed=seed,comparison_anchors=anchor,sorted_gain_vs_stock=sorted(S["sorted"]-S["stock"]),sorted_loss_vs_stock=sorted(S["stock"]-S["sorted"]),recovered_gain_vs_sorted=sorted(S["recovered"]-S["sorted"]),recovered_loss_vs_sorted=sorted(S["sorted"]-S["recovered"]),recovered_gain_vs_stock=sorted(S["recovered"]-S["stock"]),recovered_loss_vs_stock=sorted(S["stock"]-S["recovered"]),actual_guard_chain=proof)
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(3803,3809),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=recovered(a.seed)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print({k:v for k,v in r.items()if k!="case_sets"})
if __name__=="__main__":main()
