"""Training-source-only temporal drift subspace generalization; not prediction."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
from collections import defaultdict
def dec(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def load(path):
 H=hashlib.sha256();P=defaultdict(dict);t=None;pr={}
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="probe_recovery":pr[d["phase"],d["source"]]=d
  elif st=="all_rival_probe":
   phase=d["phase"];sid=d["source"];r=pr[phase,sid];assert d["kind"]=="actual_current_training_probe"and r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["authority"] and r["feature"]["sha256"]==d["feature"]["sha256"]
   assert sid not in P[phase];P[phase][sid]=(dec(d["feature"]),d["target"],d["row"],r["projector_sha"])
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE" and [len(P[i])for i in (2,3,4)]==[18,36,54]
 assert all(len({v[3]for v in P[i].values()})==1 for i in (2,3,4))
 return P,t,H.hexdigest()
def pairs(P,a,b):
 K=sorted(P[a].keys()&P[b].keys());assert len(K)==len(P[a])
 for k in K:assert P[a][k][1:3]==P[b][k][1:3]
 return K,np.stack([P[b][k][0]-P[a][k][0]for k in K])
def stat(D,B):
 den=float(np.sum(D*D));return float(np.sum((D@B)**2)/max(den,1e-30))
def run(path):
 P,t,h=load(path);K,D=pairs(P,2,3);L,E=pairs(P,3,4)
 same=np.array([k in K for k in L]);assert same.sum()==18 and (~same).sum()==18
 # Training drift earlier phase only; no fit on test later drift.
 _,s,V=np.linalg.svd(D,full_matrices=False);m=D.mean(0)
 rng=np.random.default_rng(106)
 R=[]
 for k in (1,2,4,8,12,16):
  B=V[:k].T
  rand=[np.linalg.qr(rng.normal(size=(D.shape[1],k)),mode="reduced")[0]for _ in range(32)]
  R.append(dict(rank=k,train=stat(D,B),repeated_test=stat(E[same],B),new_context_test=stat(E[~same],B),random_repeated_mean=float(np.mean([stat(E[same],q)for q in rand])),random_new_mean=float(np.mean([stat(E[~same],q)for q in rand]))))
 return dict(status="ACTUAL_SOURCE_TEMPORAL_DRIFT_SUBSPACE",seed=t["seed"],arm=t["arm"],raw_sha256=h,train_sources=K,test_sources=L,train_energy=float(np.sum(D*D)),test_repeat_energy=float(np.sum(E[same]**2)),test_new_energy=float(np.sum(E[~same]**2)),singular_values=s.tolist(),mean_direction_repeat=stat(E[same],(m/np.linalg.norm(m))[:,None]),mean_direction_new=stat(E[~same],(m/np.linalg.norm(m))[:,None]),ranks=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["mean_direction_repeat"],r["mean_direction_new"],[(q["rank"],round(q["train"],4),round(q["repeated_test"],4),round(q["new_context_test"],4),round(q["random_new_mean"],4))for q in r["ranks"]],flush=True)
if __name__=="__main__":main()
