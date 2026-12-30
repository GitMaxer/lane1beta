"""Actual only: archived acquired source and measured teacher span."""
import argparse,base64,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"y128"))
from selected_archive import selected
from basis import Span,dense
def dec(r):
 b=base64.b64decode(r["b64"],validate=True)
 assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def load(seed):
 folder="y150"if seed==3823 else"y136";stem=f"{seed}-stop_quarter"
 b=ROOT/folder/"evidence"/stem
 man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 assert proof["status"]=="INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS"and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]
 Q={};T={};pending=None;events=[]
 for d in selected(man,rec,lambda d:d["stage"]in("all_rival_probe","terminal_dose","margin_guard")):
  st=d["stage"]
  if st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=dec(d["feature"])
  elif st=="terminal_dose":
   assert pending is None and d["mode"]=="uniform_quarter";pending=d
  elif st=="margin_guard" and d["lesson_id"].startswith("wave7-"):
   sid=d["lesson_id"].split("-",2)[2]
   if d["role"]=="ONSET":
    assert sid not in T;T[sid]=dec(d["feature"])
   else:
    assert pending and pending["source"]==sid and [r["source"]for r in d["records"]]==list(T)
    z=dec(pending["original_direction"]);assert np.array_equal(z*.25,dec(d["projected"]))
    events.append((sid,np.stack([T[k]for k in T]),z));pending=None
 assert pending is None and len(Q)==36 and len(events)==len(proof["dose_records"])
 return np.stack([Q[k]for k in sorted(Q)]),events,proof["raw_sha256"]
def run(seed,reps):
 H,events,sha=load(seed);result=[];B=Span(H)
 for sid,T,z in events:
  r,n=B.project(H,T,z);d,m=dense(np.vstack((H,T)),z);err=float(np.max(np.abs(r-d)));prot=float(np.max(np.abs(np.vstack((H,T))@r)))
  assert n==m and err<1e-9 and prot<1e-8
  q=.25*z+.75*r;ref=.25*z+.75*d
  result.append(dict(source=sid,rank=n,error=err,protected_dot=prot,fp32_direction_exact=np.array_equal(q.astype(np.float32),ref.astype(np.float32)),fp32_max_error=float(np.max(np.abs(q.astype(np.float32)-ref.astype(np.float32))))))
 def trial(mode):
  t0=time.perf_counter_ns()
  if mode=="incremental":
   b=Span(H)
   for sid,T,z in events:b.project(H,T,z)
  else:
   for sid,T,z in events:dense(np.vstack((H,T)),z)
  return (time.perf_counter_ns()-t0)/1e6
 timings={k:[]for k in ("dense","incremental")}
 for i in range(reps):
  for mode in (("dense","incremental")if i%2==0 else("incremental","dense")):timings[mode].append(trial(mode))
 return dict(seed=seed,raw_sha256=sha,events=result,fallbacks=B.fallbacks,timings=timings,median_ms={k:float(np.median(v))for k,v in timings.items()},execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--reps",type=int,default=31);a=p.parse_args()
 r=[run(seed,a.reps)for seed in (3803,3809,3823)]
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 for d in r:print(d["seed"],len(d["events"]),d["fallbacks"],d["median_ms"],sum(q["fp32_direction_exact"]for q in d["events"]),max(q["error"]for q in d["events"]))
if __name__=="__main__":main()
