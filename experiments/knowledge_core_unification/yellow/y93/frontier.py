"""Offline sensitivity of Y85 teacher-dot/read-dot preservation frontier.
Selection from already recorded feasible local directions, not held outcomes.
"""
import argparse,json
from pathlib import Path
import numpy as np
from actual_loader import load,dec,score
from slab import margins
def run(path,y85):
 h,W,probes,hist,arm,chain,wsha=load(path)
 actual=json.load(Path(y85).open());assert actual["actual_W_sha"]==wsha and actual["raw_prefix_sha256"]==h
 R=[]
 for threshold in (.90,.95,.98,1.):
  a=[]
  for c in actual["candidates"]:
   sid=c["source"];m=c["solver"];q=dec(probes[sid]["feature"]).astype(np.float64);x=hist[sid]["x"].astype(np.float64);e=hist[sid]["e"].astype(np.float64);g=hist[sid]["g"];t=hist[sid]["target"]
   # Base included. Higher thresholds are only tightening Y85's verified
   # feasible set; no previously ineligible candidate can be admitted.
   pool=[dict(mix=0.,dot_x=m["base_teacher_dot"],dot_q=m["base_read_dot"])]
   pool.extend(v for v in m["candidates"]if v["eligible"]and v["dot_x"]>=threshold*m["base_teacher_dot"]-1e-10)
   v=max(pool,key=lambda z:(z["dot_q"],z["dot_x"],-z["mix"]))
   S=score(W,np.stack([x,q]));y=np.array([t,t]);b=margins(S,y)
   after=margins(S+g*np.outer([v["dot_x"],v["dot_q"]],e),y)
   a.append(dict(source=sid,mix=v["mix"],teacher_ratio=v["dot_x"]/m["base_teacher_dot"],read_dot_ratio=v["dot_q"]/m["base_read_dot"]if m["base_read_dot"]>0 else None,teacher_margin_gain=float(after[0]-b[0]),read_margin_gain=float(after[1]-b[1]),read_dot_improved=v["dot_q"]>m["base_read_dot"]+1e-10))
  R.append(dict(teacher_floor=threshold,sources=len(a),improved=sum(v["read_dot_improved"]for v in a),min_teacher_ratio=min(v["teacher_ratio"]for v in a),teacher_gain=sum(v["teacher_margin_gain"]for v in a),read_gain=sum(v["read_margin_gain"]for v in a),rows=a))
 return dict(status="DETACHED_FRONTIER_SENSITIVITY",actual_W_sha=wsha,raw_prefix_sha256=h,thresholds=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("y85",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.raw,a.y85)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 for r in d["thresholds"]:print({k:v for k,v in r.items()if k!="rows"})
if __name__=="__main__":main()
