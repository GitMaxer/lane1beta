"""Exact post-hoc held read/weight margin decomposition, never fit from held."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
 b=base64.b64decode(r["b64"],validate=True)
 assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def score(W,Q):
 a=np.empty((len(Q),50257),np.float64)
 for lo in range(0,50257,4096):a[:,lo:lo+4096]=Q@W[:,lo:lo+4096].numpy().astype(np.float64)
 return a
def margin(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def read_panel(d):
 rk=d["ranks"][0];assert rk["position"]==0 and rk["eventful"]
 zs=[dec(e["read"])for e in d["events"]if e["stage"]=="decoder_component" and e["pos"]==0]
 a=[z for z in zs if data_sha256(torch.from_numpy(z))==rk["feature_sha256"]]
 assert len(a)==1 and a[0].shape==(516,)
 raw=base64.b64decode(rk["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rk["score_f32_sha256"]
 s=np.frombuffer(raw,np.float32).copy();assert len(s)==50257 and int(s.argmax())==rk["winner"]
 rows=[r["row"]for r in d["scoped"]if r["stage"]=="relation_selected"and r["authority"]]
 assert len(rows)<=1
 return dict(x=a[0].astype(np.float64),target=rk["target"],scores=s,exact=d["exact"],first_correct=rk["winner"]==rk["target"],row=rows[0]if rows else None,feature_sha=rk["feature_sha256"],score_sha=rk["score_f32_sha256"],learned_EOS=d["actual"]["learned_eos"])
def run(path):
 H=hashlib.sha256();W0=None;W1=None;end=0;anchor=None;pending=None;latest=None;chain=0;pr={};P={};t=None;last_writer=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   if W0 is None:W0=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W0[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert end==50257 and W1 is None and d["weight_sha"]==sha(W0.numpy()) and d["logical_sha"]==data_sha256(W0)
   anchor=d;W1=W0.clone()
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe" and d["row"]not in pr
   pr[d["row"]]=dict(source=d["source"],x=dec(d["feature"]).astype(np.float64),target=d["target"])
  elif st=="panel" and d["tag"]in ("B","rehearsal"):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=read_panel(d)
  elif st=="margin_guard" and W1 is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.
   assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W1.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W1.shape[1]))
   for lo in range(0,W1.shape[0],tile):W1[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],wb,sha(W1.numpy()));chain+=1
  elif st=="writer" and W1 is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W1.numpy())
   last_writer=r["w_after"]
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE" and anchor and len(pr)==36 and pending is None and last_writer==sha(W1.numpy()) and chain>0
 keys=sorted(k for tag,k in P if tag=="B");assert len(keys)==36 and set(P)=={(tag,k)for tag in ("B","rehearsal")for k in keys}
 X=np.stack([P["B",k]["x"]for k in keys]);Y=np.stack([P["rehearsal",k]["x"]for k in keys]);targets=np.array([P["B",k]["target"]for k in keys])
 assert all(P["B",k]["target"]==P["rehearsal",k]["target"] for k in keys)
 s00=score(W0,X);s01=score(W0,Y);s10=score(W1,X);s11=score(W1,Y)
 err0=float(np.max(np.abs(s00-np.stack([P["B",k]["scores"]for k in keys]))));err1=float(np.max(np.abs(s11-np.stack([P["rehearsal",k]["scores"]for k in keys]))))
 assert max(err0,err1)<3e-5
 a,b,c,d=(margin(s,targets)for s in (s00,s01,s10,s11))
 R=[]
 for j,k in enumerate(keys):
  p=P["B",k];q=P["rehearsal",k];row=p["row"];assert row==q["row"]
  weight=.5*((c[j]-a[j])+(d[j]-b[j]));read=.5*((b[j]-a[j])+(d[j]-c[j]))
  assert abs(weight+read-(d[j]-a[j]))<1e-10
  assert p["first_correct"]==bool(a[j]>0)and q["first_correct"]==bool(d[j]>0)
  rr=dict(key=k,row=row,target=int(targets[j]),before_exact=p["exact"],after_exact=q["exact"],before_first=p["first_correct"],after_first=q["first_correct"],m00=float(a[j]),m01=float(b[j]),m10=float(c[j]),m11=float(d[j]),weight_effect=float(weight),read_effect=float(read),feature_cos=float(X[j]@Y[j]/(np.linalg.norm(X[j])*np.linalg.norm(Y[j]))),feature_delta=float(np.linalg.norm(Y[j]-X[j])),same_read_sha=p["feature_sha"]==q["feature_sha"])
  if row is not None:
   v=pr[row];assert v["target"]==targets[j]
   u=v["x"];ss0=score(W0,u[None,:]);ss1=score(W1,u[None,:])
   rr.update(source=v["source"],source_read_cos=float(u@X[j]/(np.linalg.norm(u)*np.linalg.norm(X[j]))),source_m0=float(margin(ss0,targets[j:j+1])[0]),source_m1_frozen=float(margin(ss1,targets[j:j+1])[0]))
  R.append(rr)
 return dict(status="EXACT_POSTHOC_HELD_READ_WEIGHT_DECOMPOSITION",seed=t["seed"],arm=t["arm"],raw_sha256=H.hexdigest(),W0_sha=anchor["weight_sha"],W1_sha=sha(W1.numpy()),observed_score_max_error=max(err0,err1),chain_updates=chain,records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(path)for path in a.raw]
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 for v in r:
  R=v["records"];lost=[q for q in R if q["before_first"]and not q["after_first"]]
  print(v["arm"],dict(score_maxerr=v["observed_score_max_error"],same_features=sum(q["same_read_sha"]for q in R),actual_first_lost=len(lost),weight_only_lost=sum(q["m10"]<=0 for q in lost),read_only_lost=sum(q["m01"]<=0 for q in lost),source_positive_still=sum(q.get("source_m1_frozen",-1)>0 for q in lost),mean_read_cos=sum(q["feature_cos"]for q in R)/len(R),same_source_sign=sum((q["source_m0"]>0)==q["before_first"]for q in R if "source_m0"in q)),flush=True)
if __name__=="__main__":main()
