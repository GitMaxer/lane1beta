"""Actual four-arm comparison from independently qualified archives, no held selection."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def want(q):
 return q["stage"]in ("terminal","selection","current_global_snapshot","comparison_anchor")or(q["stage"]=="panel"and q["tag"]in ("A","B","training_probe-2","training_probe-pair-pre","rehearsal"))
def collect(rows):
 P={};t=None;sel=None;G=None;C={}
 for d in rows:
  st=d["stage"]
  if st=="panel":
   k=(d["tag"],d["key"]);assert k not in P
   P[k]=dict(exact=bool(d["exact"]),EOS=bool(d["actual"]["learned_eos"]),fields={f:sh(d[f])for f in FIELDS},owner=d["owner_after"])
  elif st=="terminal":t=d
  elif st=="selection":sel=d
  elif st=="current_global_snapshot":G=d
  elif st=="comparison_anchor":C[d["label"]]=d
 assert t["status"]=="COMPLETE"and t["seed"]==3809 and len(P)==162 and sel
 return P,t,sel,G,C
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[1];old={}
 for name,folder,stem in (("stock","y108","3809-stock"),("quarter","y136","3809-stop_quarter"),("global","y140","3809-global_q6")):
  dest=root/folder/"evidence";m=dest/(stem+".native.parts.json");r=dest/(stem+".archive.json")
  proof=json.loads(r.read_text());old[name]=(proof["raw_sha256"],collect(selected(m,r,want)))
 H=hashlib.sha256()
 def lines():
  for l in a.raw.open("rb"):
   H.update(l);d=json.loads(l)
   if want(d):yield d
 old["combo"]=(None,collect(lines()));old["combo"]=(H.hexdigest(),old["combo"][1])
 P,t,sel,G,C=old["combo"][1];A,at,asel,AG,AC=old["global"][1]
 assert t["physical_ticks"]==t["train_ticks"]==1200 and at["physical_ticks"]==at["train_ticks"]==1200 and t["arm"]=="global_q6_stop_quarter"
 assert G["source_feature_sha"]==AG["source_feature_sha"]and G["optimum"]==AG["optimum"]and sel["chosen"]==asel["chosen"]
 pre=[k for k in P if k[0]!="rehearsal"];assert len(pre)==126
 parity={}
 for name,(h,(Q,u,ss,gg,cc))in old.items():
  assert set(P)==set(Q)and all(P[k]["fields"]==Q[k]["fields"]for k in pre)
  parity[name]=sum(P[k]["owner"]==Q[k]["owner"]for k in pre)
 sets={name:{k for ph,k in Q if ph=="rehearsal"and Q[ph,k]["exact"]}for name,(_, (Q,*_)) in old.items()}
 base={k for ph,k in P if ph=="B"and P[ph,k]["exact"]}
 counts={k:len(v)for k,v in sets.items()}
 d=dict(status="EXACT_Y153_ACTUAL_INTERACTION_COMPARISON",seed=3809,raw_hashes={k:v[0]for k,v in old.items()},initial_B=len(base),predose_observable_panels=126,predose_all_six_fields_exact=True,full_owner_match_counts=parity,exact_q6_selection_and_order=True,counts=counts,interaction=counts["combo"]-counts["global"]-counts["quarter"]+counts["stock"],retained={k:len(v&base)for k,v in sets.items()},recovered={k:len(v-base)for k,v in sets.items()},combo_gain_vs_global=sorted(sets["combo"]-sets["global"]),combo_loss_vs_global=sorted(sets["global"]-sets["combo"]),unique_combo=sorted(sets["combo"]-(sets["global"]|sets["quarter"])),natural_EOS={k:sum(r["EOS"]for (ph,_),r in Q.items()if ph=="rehearsal")for k,(_, (Q,*_)) in old.items()},comparison_anchors=C,execution_permitted=False)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
