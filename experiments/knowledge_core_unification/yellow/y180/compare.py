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
 assert r["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and proof["raw_sha256"]==r["raw_sha256"]and proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS")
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
def fresh():
 D={"stock":collect("y108","3803-stock",3803),"quarter":collect("y136","3803-stop_quarter",3803),"sorted":collect("y151","3803-historical_sorted",3803),"combo":collect("y179","3803-historical_sorted_stop_quarter",3803)}
 assert D["stock"]["selected"]==D["quarter"]["selected"]and D["sorted"]["selected"]==D["combo"]["selected"]and set(D["stock"]["selected"])==set(D["sorted"]["selected"])
 A=D["sorted"]["anchors"];B=D["combo"]["anchors"];assert set(A)==set(B)=={"initial","predose",*(f"wave{i}"for i in range(1,7))}
 anchor={}
 for k in A:
  a,b=A[k],B[k];assert a["schema"]==b["schema"]=="Y152_EXPLICIT_WALL_CLOCK_COMPARISON_ONLY"and a["clock"]==b["clock"]and a["omitted_path_sha"]==b["omitted_path_sha"]and a["timestamp_count"]==b["timestamp_count"]
  anchor[k]=dict(full_equal=a["full_sha"]==b["full_sha"],timestamp_only_equal=a["comparison_sha"]==b["comparison_sha"],timestamp_equal=a["timestamp_sha"]==b["timestamp_sha"])
 assert D["sorted"]["global_ref"]["source_feature_sha"]==D["combo"]["global_ref"]["source_feature_sha"]and D["sorted"]["global_ref"]["optimum"]==D["combo"]["global_ref"]["optimum"]
 r=compare(D);S={k:set(v)for k,v in r["case_sets"].items()};C=r["counts"]
 r.update(status="EXACT_Y180_INDEPENDENT_3803_ORDER_DOSE_FACTORIAL",seed=3803,interaction=C["combo"]-C["sorted"]-C["quarter"]+C["stock"],comparison_anchors=anchor,sorted_gain_vs_stock=sorted(S["sorted"]-S["stock"]),sorted_loss_vs_stock=sorted(S["stock"]-S["sorted"]),combo_gain_vs_sorted=sorted(S["combo"]-S["sorted"]),combo_loss_vs_sorted=sorted(S["sorted"]-S["combo"]))
 return r
def reverse():
 D={"greedy":collect("y108","3809-stock",3809),"forward":collect("y151","3809-historical_sorted",3809),"reverse":collect("y151","3809-historical_reverse",3809)}
 assert set(D["greedy"]["selected"])==set(D["forward"]["selected"])==set(D["reverse"]["selected"])
 # Reverse within each context, not reverse the context interleave.
 assert all(D["reverse"]["selected"][i::2]==list(reversed(D["forward"]["selected"][i::2]))for i in(0,1))
 r=compare(D);S={k:set(v)for k,v in r["case_sets"].items()}
 r.update(status="EXACT_Y180_KNOWN_3809_FORWARD_REVERSE_ORDER_CONTROL",seed=3809,reverse_gain_vs_forward=sorted(S["reverse"]-S["forward"]),reverse_loss_vs_forward=sorted(S["forward"]-S["reverse"]))
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument("--cohort",choices=("fresh","reverse"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=fresh()if a.cohort=="fresh"else reverse()
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print({k:v for k,v in r.items()if k!="case_sets"})
if __name__=="__main__":main()
