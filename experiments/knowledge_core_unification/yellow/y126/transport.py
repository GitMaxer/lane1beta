"""Cross-context source-only feature drift prediction, frozen actual W."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from audit_chain import dec,score,margin,sha
from ziwago.organism.trainer_handoff import data_sha256

def fit_predict(x,y,q,mode):
 if mode=="identity":return q.copy()
 delta=y-x;mean=delta.mean(0)
 if mode=="translation":return q+mean
 a=x-x.mean(0);b=delta-mean;g=a@a.T
 lam=float(mode.split("-")[1])*np.trace(g)/len(x)
 assert lam>0
 return q+mean+(q-x.mean(0))@a.T@np.linalg.solve(g+lam*np.eye(len(a)),b)

def run(raw,proof_path):
 proof=json.loads(proof_path.read_text());assert proof["status"]=="INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS"and proof["execution_permitted"]is False
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;P={};M={};latest=None;mid=None;t=None;anchor=False
 for line in raw.open("rb"):
  H.update(line);d=json.loads(line);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st in ("all_rival_probe","midpoint_probe"):
   k=d["source"];D=P if st=="all_rival_probe"else M
   assert d["kind"]=="actual_current_training_probe"and k not in D
   D[k]=(d,dec(d["feature"]).astype(np.float64))
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert not anchor and end==50257 and d["weight_sha"]==sha(W.numpy());anchor=True
  elif st=="margin_guard"and anchor and mid is None:
   wave=int(d["lesson_id"].split("-")[0][4:]);assert wave==7
   rawscore=base64.b64decode(latest["score_f32_b64"],validate=True)
   assert hashlib.sha256(rawscore).hexdigest()==latest["score_f32_sha256"]and sha(W.numpy())==d["teacher_w_before"]
   error=-torch.softmax(torch.tensor(np.frombuffer(rawscore,np.float32).copy()),dim=0);error[d["target"]]+=1.
   assert sha(error.numpy())==d["native_error_sha"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],error),alpha=d["gain"])
  elif st=="midpoint_refresh":
   assert mid is None and len(P)==len(M)==36 and set(P)==set(M)and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)
   mid=d
  elif st=="terminal":t=d
 assert mid and t["status"]=="COMPLETE"and H.hexdigest()==proof["raw_sha256"]
 K=sorted(P)
 assert all(all(P[k][0][r]==M[k][0][r]for r in ("source","target","row","pair_id"))and mid["prior_features"][k]==P[k][0]["feature"]["sha256"]and mid["observed_features"][k]==M[k][0]["feature"]["sha256"]for k in K)
 X=np.stack([P[k][1]for k in K]);Y=np.stack([M[k][1]for k in K]);target=np.array([P[k][0]["target"]for k in K]);groups=np.array([k.split("-")[1]for k in K]);assert len(set(groups))==4
 truth=score(W,Y);m=margin(truth,target);winner=truth.argmax(1);modes=("identity","translation","ridge-0.01","ridge-0.1","ridge-1")
 R=[]
 for g in sorted(set(groups)):
  test=groups==g;train=~test;assert int(test.sum())==9 and int(train.sum())==27
  for mode in modes:
   z=fit_predict(X[train],Y[train],X[test],mode);S=score(W,z);a=margin(S,target[test]);ids=np.flatnonzero(test)
   for i,j in enumerate(ids):
    R.append(dict(mode=mode,group=g,source=K[j],error=float(np.linalg.norm(z[i]-Y[j])),identity_error=float(np.linalg.norm(X[j]-Y[j])),cos=float(z[i]@Y[j]/(np.linalg.norm(z[i])*np.linalg.norm(Y[j]))),margin_error=float(abs(a[i]-m[j])),top1_actual_match=bool(S[i].argmax()==winner[j]),target_correct_actual=bool(winner[j]==target[j]),target_correct_predicted=bool(S[i].argmax()==target[j])))
 A={}
 for mode in modes:
  r=[x for x in R if x["mode"]==mode];A[mode]=dict(sources=len(r),mean_error=float(np.mean([x["error"]for x in r])),mean_cos=float(np.mean([x["cos"]for x in r])),mean_margin_error=float(np.mean([x["margin_error"]for x in r])),actual_top1_agreement=sum(x["top1_actual_match"]for x in r),actual_correct=sum(x["target_correct_actual"]for x in r),predicted_correct=sum(x["target_correct_predicted"]for x in r))
 return dict(status="EXACT_SOURCE_GROUP_HELDOUT_DRIFT_DIAGNOSTIC",seed=t["seed"],arm=t["arm"],raw_sha256=H.hexdigest(),midpoint_weight_sha=mid["weight_sha"],aggregates=A,records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,a.proof)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r["aggregates"])
if __name__=="__main__":main()
