"""Actual source-only schedule proxy; independent exact DP enumeration."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import dec
from selected_archive import selected
from order_dp import scores,value,exact,enumerate_paths
def load(folder,stem):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 assert proof["status"]in ("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS")and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]
 Q={};s=None;t=None;anchor=None
 for d in selected(man,rec,lambda d:d["stage"]in("all_rival_probe","selection","terminal","projector_chain_anchor")):
  if d["stage"]=="all_rival_probe":assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=dec(d["feature"]).astype(np.float64)
  elif d["stage"]=="selection":s=d
  elif d["stage"]=="terminal":t=d
  elif d["stage"]=="projector_chain_anchor":anchor=d
 assert len(Q)==36 and s["chosen"]==t["chosen"]and len(s["chosen"])==12 and t["status"]=="COMPLETE"and t.get("physical_ticks",t["train_ticks"])==1200 and t["train_ticks"]==1200
 return dict(Q=Q,chosen=s["chosen"],seed=t["seed"],actual=t["final"]["all"],raw=proof["raw_sha256"],W0=anchor["weight_sha"])
def evaluate(D):
 S=next(iter(D.values()));names=sorted(S["chosen"]);g=[int(s.split("-")[1])for s in names];P={k:tuple(names.index(s)for s in d["chosen"])for k,d in D.items()}
 assert all(d["W0"]==S["W0"]and set(d["chosen"])==set(S["chosen"])and set(d["Q"])==set(S["Q"])and all(np.array_equal(d["Q"][k],S["Q"][k])for k in S["Q"])for d in D.values())
 Q=np.stack([S["Q"][s]for s in names]);out={}
 for center in(False,True):
  a,r,b=scores(Q,center);v,path,states=exact(a,r,b,g);enum=enumerate_paths(a,r,b,g,P);assert enum["count"]==518400 and abs(enum["max"]-v)<1e-12
  for k,p in P.items():
   p=np.array(p);enum["pinned"][k].update(adjacent_diversity=float(a[p[:-1],p[1:]].sum()),late_typicality=float(b@r[p]))
  out["centered"if center else"raw"]=dict(optimum=v,order=[names[i]for i in path],DP_states=states,enumeration=enum)
 return dict(seed=S["seed"],actual={k:d["actual"]for k,d in D.items()},raw_hashes={k:d["raw"]for k,d in D.items()},metrics=out)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 R=[evaluate({"greedy":load("y108","3809-stock"),"sorted":load("y151","3809-historical_sorted")}),evaluate({"slots":load("y151","3809-optimal_replaced"),"sorted":load("y140","3809-global_q6")})]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for d in R:print(d["actual"],{k:v["enumeration"]["pinned"]for k,v in d["metrics"].items()})
if __name__=="__main__":main()
