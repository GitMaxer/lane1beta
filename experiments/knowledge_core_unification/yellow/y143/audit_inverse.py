"""Independent actual source calibration and full native decoder read verification."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
 x=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(x).hexdigest()==r["sha256"]
 return np.frombuffer(x,np.float32).reshape(r["shape"]).copy()
def score(W,Q):
 a=np.empty((len(Q),50257),np.float64)
 for lo in range(0,50257,4096):a[:,lo:lo+4096]=Q@W.numpy()[:,lo:lo+4096].astype(np.float64)
 return a
def margin(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def dig(x):return data_sha256(torch.from_numpy(x))
def selected(p):
 q=[r["row"]for r in p["scoped"]if r["stage"]=="relation_selected"and r["authority"]]
 assert len(q)<=1
 return q[0]if q else None
def run(path):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;n=0;last=None;t=None;P={};R={};C={};A=[];result=None
 modes=("source_calibrated","opposite","wrong_source","stock_repeat")
 for line in path.open("rb"):
  H.update(line);d=json.loads(line);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="paired_source_probe":
   k=(d["phase"],d["source"]);assert k not in R and d["authority"]and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"
   v=d["positions"]["0"];x=dec(v["feature"]);assert x.shape==(516,)and v["feature_digest"]==dig(x)and d["projector_sha"]==data_sha256(W)
   R[k]=(d,x.astype(np.float64))
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"]and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));n+=1
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="inverse_calibration":
   assert d["source"]not in C;C[d["source"]]=d
  elif st=="inverse_actual_read":A.append(d)
  elif st=="panel" and d["tag"]in ("rehearsal",*modes):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=d
  elif st=="inverse_native_result":assert result is None;result=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and result and n>0 and pending is None and last==sha(W.numpy())and len(R)==72 and len(C)==36 and len(P)==180
 K=sorted(C);I=np.arange(36);X=np.stack([R["pre",k][1]for k in K]);Y=np.stack([R["post",k][1]for k in K]);D=X-Y;y=np.array([R["post",k][0]["target"][0]for k in K])
 alphas=np.array([0.,.25,.5,1.]);M=np.stack([margin(score(W,Y+a*D),y)for a in alphas]);best=M.argmax(0);best=np.where(M[best,I]>M[0]+1e-4,best,0)
 rowbank={}
 for j,k in enumerate(K):
  a,b=(R[p,k][0]for p in ("pre","post"));r=C[k]
  assert a["row"]==b["row"]==r["row"]and a["target"]==b["target"]and r["target"]==y[j]and r["row"]not in rowbank
  assert a["positions"]["0"]["feature"]["sha256"]==r["pre_feature_sha"]and b["positions"]["0"]["feature"]["sha256"]==r["post_feature_sha"]
  assert r["alpha"]==alphas[best[j]]and np.max(np.abs(M[:,j]-r["margins"]))<1e-10
  delta=D[j]*alphas[best[j]];assert np.array_equal(dec(r["delta"]),delta.astype(np.float32))
  group=[i for i,s in enumerate(K)if s.split("-")[1]==k.split("-")[1]];wrong=group[(group.index(j)+1)%len(group)]
  v=D[wrong];sham=v*np.linalg.norm(delta)/np.linalg.norm(v)
  assert r["wrong_source"]==K[wrong]and np.max(np.abs(dec(r["wrong"])-sham.astype(np.float32)))<=1e-8
  rowbank[r["row"]]=r
 # A real eventful read must be the same initial physical observation as
 # stock, before applying its source-specific correction. No target choice.
 screen={}
 for r in A:
  mode=r["mode"];sid=r["source"];row=r["row"];p=P[mode,sid];base=P["rehearsal",sid]
  assert mode in modes[:-1]and r["position"]==0 and r["current_fact"]and r["eventful"] and selected(p)==selected(base)==row
  q=rowbank[row];assert q["source"]==r["calibration_source"]and q["alpha"]==r["alpha"]
  delta=dec(q["wrong"])if mode=="wrong_source"else dec(q["delta"])*(-1 if mode=="opposite"else 1)
  assert np.array_equal(delta,dec(r["delta"]))and np.array_equal(dec(r["base"])+delta,dec(r["actual"]))
  screen.setdefault((mode,sid),[]).append(r)
 records=[];mx=0.;corrected=0
 for (mode,k),p in P.items():
  b=P["rehearsal",k];assert p["owner_after"]==b["owner_after"]==result["owner"]and p["sidecar_after"]==b["sidecar_after"]
  if mode=="stock_repeat":assert all(p[f]==b[f]for f in ("actual","ranks","events","receipts","scoped","owner_after","sidecar_after"))
  for rank in p["ranks"]:
   if not rank["eventful"]:continue
   pos=rank["position"];features=[dec(e["read"])for e in p["events"]if e["stage"]=="decoder_component"and e["pos"]==pos]
   got=[x for x in features if dig(x)==rank["feature_sha256"]];assert len(got)==1
   raw=base64.b64decode(rank["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rank["score_f32_sha256"]
   S=score(W,got[0][None,:].astype(np.float64))[0];observed=np.frombuffer(raw,np.float32);err=float(np.max(np.abs(S-observed)));mx=max(mx,err);assert err<3e-5 and int(observed.argmax())==rank["winner"]
   if pos==0 and mode in modes[:-1]:
    matches=[r for r in screen[mode,k]if dig(dec(r["actual"]))==rank["feature_sha256"]];assert matches
    base_rank=b["ranks"][0];assert base_rank["eventful"]and all(dig(dec(r["base"]))==base_rank["feature_sha256"]for r in matches)
    corrected+=1
  expected=p["expected"];ok=p["actual"]["decision_ids"]==expected and p["actual"]["learned_eos"]and p["actual"]["eventless_decisions"]==0
  assert bool(ok)==bool(p["exact"])
  records.append(dict(mode=mode,key=k,exact=bool(p["exact"]),first=bool(p["ranks"]and p["ranks"][0]["eventful"]and p["ranks"][0]["winner"]==p["ranks"][0]["target"]),EOS=bool(p["actual"]["learned_eos"]),eval_ticks=p["actual"]["physical_ticks"]))
 assert corrected==108
 summary={}
 for mode in ("rehearsal",*modes):
  q=[r for r in records if r["mode"]==mode];assert len(q)==36
  summary["stock"if mode=="rehearsal"else mode]=dict(exact=sum(r["exact"]for r in q),first=sum(r["first"]for r in q),EOS=sum(r["EOS"]for r in q),eval_ticks=sum(r["eval_ticks"]for r in q))
 assert summary==result["modes"]==t["inverse_modes"]
 return dict(status="INDEPENDENT_Y143_NATIVE_INVERSE_PASS",seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=n,actual_read_corrections=len(A),verified_actual_first_reads=corrected,max_full_score_error=mx,summary=summary,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["summary"],r["max_full_score_error"])
if __name__=="__main__":main()
