"""Actual local one-step target-margin reachability, not native future learning."""
import argparse,base64,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert sha(b)==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def margins(s,t):
 q=s.copy();q[t]=-np.inf;return float(s[t]-q.max())
def local(S,e,x,z,g,t,floor=.05):
 S=np.asarray(S,np.float64);e=np.asarray(e,np.float64);x=np.asarray(x,np.float64);z=np.asarray(z,np.float64)
 a=float(x@z);cap=float(x@x);c=g*(e[t]-e);slack=floor-(S[t]-S)
 rival=np.arange(len(S))!=t
 assert np.all(c[rival]>0)and cap>0 and abs(a-cap)<1e-8
 need=max(0.,float(np.max(slack[rival]/c[rival])))
 post=S+g*a*e
 return dict(before=margins(S,t),after=margins(post,t),required_ratio=need/cap,positive_after=margins(post,t)>0.,floor_reachable=need<=cap,update_credit=a,cap=cap)
def run(path):
 H=hashlib.sha256();last=None;on=[];t=None;eventless=[];seen=Counter()
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);s=d["stage"]
  if s=="relation_token_result":last=d
  elif s=="margin_guard"and d["role"]=="ONSET":
   k=d["lesson_id"].split("-",2)[2];w=int(d["lesson_id"].split("-")[0][4:]);assert last["source"]==k and last["pos"]==0 and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"];S=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(S),dim=0);e[d["target"]]+=1.;assert sha(e.numpy().tobytes())==d["native_error_sha"]
   x=decode(d["feature"]);z=decode(d["projected"]);assert x.tobytes()==z.tobytes()
   on.append(dict(source=k,wave=w,phase=(w-1)//3+1,repeat=(w-1)%3+1,target=d["target"],**local(S,e.numpy(),x,z,d["gain"],d["target"])))
  elif s=="writer"and d["receipt"]["role"]=="ONSET":
   r=d["receipt"];seen[r["lesson_id"].split("-",2)[2]]+=1
   if not r["scored"]:eventless.append(dict(lesson=r["lesson_id"],wave=d["wave"]))
  elif s=="terminal":t=d
 assert t["status"]=="COMPLETE"and len(seen)==72 and sum(seen.values())==216 and len(on)+len(eventless)==216 and all(v==3 for v in seen.values())
 R=[]
 for rep in (1,2,3):
  q=[v for v in on if v["repeat"]==rep];before=np.array([v["before"]for v in q]);after=np.array([v["after"]for v in q]);need=np.array([v["required_ratio"]for v in q]);R.append(dict(repeat=rep,actual_scored=len(q),eventless=72-len(q),already_floor=int((before>=.05).sum()),positive_after=int((after>0).sum()),positive_floor_after=int((after>=.05).sum()),not_reachable_same_budget=int((need>1.).sum()),ratio_median=float(np.median(need)),ratio_p90=float(np.quantile(need,.9)),ratio_max=float(need.max())))
 return dict(raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],actual_scored=len(on),eventless=eventless,source_steps=on,summary=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["summary"])
if __name__=="__main__":main()
