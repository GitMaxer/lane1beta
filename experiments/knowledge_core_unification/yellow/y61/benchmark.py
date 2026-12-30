"""Actual historical full score/credit receipts, synthetic oracle classification."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from rectangular import RectInput,choose as rect_choose
from bounded_utility import choose as screen_choose
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert sha(b)==r["sha256"]
 return np.frombuffer(b,np.float32).reshape(r["shape"]).astype(np.float64)
def run(path):
 H=hashlib.sha256();hist={};last=None;R=[];seed=None;arm=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":seed=d["seed"];arm=d["arm"]
  elif st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]!="ONSET");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
   S=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(S),dim=0);e[d["target"]]+=1.;assert sha(e.numpy().tobytes())==d["native_error_sha"]
   rec=sha((d["lesson_id"]+d["role"]+d["feature"]["sha256"]+d["projected"]["sha256"]+d["native_error_sha"]+last["score_f32_sha256"]).encode())
   hist.setdefault(sid,{})[pos]=(decode(d["feature"]),decode(d["projected"]),S.astype(np.float64),e.numpy().astype(np.float64),d["gain"],d["target"],rec)
  elif st=="risk_snapshot":
   K=tuple(sorted(hist));assert set(K)==set(d["risk"]) and all(0 in v for v in hist.values())
   phase=d.get("phase",2);ctx=tuple(int(s.split("-")[1])for s in K);prior=tuple(range(2*(phase-1)));q=12//len(prior)
   eligible=tuple(s for s,c in zip(K,ctx)if c in prior and set(hist[s])=={0,1});missing=tuple(s for s in K if set(hist[s])!={0,1})
   X=np.stack([hist[s][0][0]for s in K]);S=np.stack([hist[s][0][2]for s in K]);y=np.array([hist[s][0][5]for s in K],np.int64)
   C=np.array([[X@hist[s][p][1]for p in(0,1)]for s in eligible]);G=np.array([[hist[s][p][4]for p in(0,1)]for s in eligible]);E=np.array([[hist[s][p][3]for p in(0,1)]for s in eligible]);pt=np.array([[hist[s][p][5]for p in(0,1)]for s in eligible],np.int64)
   known=tuple(sorted(set(map(int,y))|set(map(int,pt.flat))));pin=sha(b"historical_non_common_time_panel:"+S.tobytes())
   x=RectInput(K,eligible,tuple(range(50257)),y,S,C,G,E,pt,ctx,known,missing,tuple(hist[s][0][6]for s in K),tuple(sha((hist[s][0][6]+hist[s][1][6]).encode())for s in eligible),"synthetic_oracle",pin)
   results={};tm={}
   for method in ("bounded","dense","shortlist"):
    t=time.perf_counter();results[method]=rect_choose(x,prior=prior,quota=q,method=method,top_k=32);tm[method]=time.perf_counter()-t
   a,b=results["bounded"],results["dense"]
   for key in ("chosen","receipts","before","after","objective"):assert a[key]==b[key],key
   screen=None
   if set(hist[s].keys()=={0,1}for s in K)=={True}:
    cs=np.array([[(X@hist[s][p][1])*hist[s][p][4]for p in(0,1)]for s in K]).transpose(0,2,1);es=np.array([[hist[s][p][3]for p in(0,1)]for s in K]);t=time.perf_counter();sc=screen_choose(K,S,y,cs,es,ctx,prior,q,known);tm["Y53"]=time.perf_counter()-t
    assert sc["chosen"]==a["chosen"];delta=float(np.max(np.abs(np.array(sc["after"])-a["after"])));assert delta<1e-10
    screen=dict(chosen=sc["chosen"],direct=sc["direct"],screened=sc["screened"],max_margin_delta=delta)
   R.append(dict(phase=phase,probe_count=len(K),eligible_count=len(eligible),missing_STOP=list(missing),input_scope="historical_actual_training_scores_not_common_current_W; synthetic_oracle pin is panel digest",methods=results,timing_s=tm,shortlist_overlap=len(set(a["chosen"])&set(results["shortlist"]["chosen"])),Y53=screen))
 assert R
 return dict(seed=seed,arm=arm,raw=path.name,raw_sha256=H.hexdigest(),snapshots=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 R=[run(p)for p in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  for q in r["snapshots"]:
   b=q["methods"]["bounded"];print(r["seed"],r["arm"],q["phase"],q["probe_count"],q["eligible_count"],len(q["missing_STOP"]),q["shortlist_overlap"],b["certified_rows"],b["fallback_rows"],b["score_cell_evaluations"],b["dense_candidate_cells"],q["timing_s"],flush=True)
if __name__=="__main__":main()
