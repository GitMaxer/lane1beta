"""Actual Y65 distribution-level audit; no counterfactual physiology claims."""
import argparse,base64,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def arr(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def read(path):
 h=hashlib.sha256();w=None;t=None;P={}
 for l in path.open("rb"):
  h.update(l);d=json.loads(l)
  if d["stage"]=="native_window_selection":assert w is None;w=d
  elif d["stage"]=="panel":
   P[d["tag"],d["key"]]=bool(d["exact"])
  elif d["stage"]=="terminal":t=d
 assert w and t["status"]=="COMPLETE" and len(P)==54 and w["selected"]==[6,7,8,9]
 return h.hexdigest(),w,t,P
def aggregate(p,windows):
 d=defaultdict(float)
 for v,k in zip(p,windows):d[tuple(k)]+=float(v)
 return d
def tv(a,b):return .5*sum(abs(a.get(k,0.)-b.get(k,0.))for k in set(a)|set(b))
def gate(u,qualified,threshold=0.):
 u=np.asarray(u,dtype=np.float64);q=np.asarray(qualified,dtype=bool)
 if u.ndim!=1 or q.shape!=u.shape or not np.isfinite(u).all() or not np.isfinite(threshold)or threshold<0:raise ValueError("finite explicit forecast")
 # Strict improvement needed. No execution permission, only candidate proposal.
 eligible=np.flatnonzero(q&(u>threshold))
 return dict(status="PROPOSE_CURRENT_VALIDATION"if len(eligible)else"ABSTAIN_FORECAST_NONPOSITIVE",eligible=eligible.tolist(),execution_permitted=False)
def run(risk,benefit):
 hr,R,tr,Pr=read(risk);hb,B,tb,Pb=read(benefit)
 assert R["rng_before"]==B["rng_before"] and R["rng_after"]==B["rng_after"]and R["windows"]==B["windows"]and R["bindings"]==B["bindings"]and R["selected"]==B["selected"]and R["callbacks"]==B["callbacks"]and Pr==Pb
 assert tr["clock"]==tb["clock"]==12858 and tr["retained"]==tb["retained"]==7
 native=arr(R["native"]).astype(np.float64);native/=native.sum();n2=arr(B["native"]).astype(np.float64);n2/=n2.sum();assert np.array_equal(native,n2)
 riskp=arr(R["used"]);benefitp=arr(B["used"]);riskp=riskp.astype(np.float64)/riskp.sum(dtype=np.float64);benefitp=benefitp.astype(np.float64)/benefitp.sum(dtype=np.float64)
 u=np.array(B["proposal"]["utilities"]);r=np.array(R["proposal"]["utilities"]);qual=B["proposal"]["qualified"]
 # qualified may be per-window booleans; insist all actual source windows bound.
 assert len(qual)==len(u) and all(qual)
 agg={k:aggregate(p,R["windows"])for k,p in (("native",native),("risk",riskp),("benefit",benefitp))}
 return dict(seed=tr["seed"],risk_raw_sha=hr,benefit_raw_sha=hb,actual_same_window=R["selected"],actual_sources=R["callbacks"],seed_count=len(u),unique_physical_windows=len(agg["native"]),native_risk_tv=tv(agg["native"],agg["risk"]),native_benefit_tv=tv(agg["native"],agg["benefit"]),risk_benefit_tv=tv(agg["risk"],agg["benefit"]),expected_pre_sleep_forecast_utility={k:float(p@u)for k,p in (("native",native),("risk",riskp),("benefit",benefitp))},expected_pre_sleep_risk={k:float(p@r)for k,p in (("native",native),("risk",riskp),("benefit",benefitp))},min_utility=float(u.min()),max_utility=float(u.max()),actual_same_window_utility=float(u[6]),positive_utility_windows=int((u>0).sum()),forecast_gate=gate(u,qual),same_actual_held_panel_results=len(Pr),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("risk",type=Path);p.add_argument("benefit",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.risk,a.benefit)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
