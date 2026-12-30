"""Independent actual sleep-source read calibration and native score comparison."""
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
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;t=None;P={};R={};source_panels={};payload={};paired={};C={};A=[];result=None;inventory={};forecast=None;preW=None
 modes=("source_calibrated","opposite","wrong_source","stock_repeat")
 for line in path.open("rb"):
  H.update(line);d=json.loads(line);st=d["stage"]
  if st=="native_pair_credit":paired[d["pair_id"]]=d
  elif st=="payload":payload[d["source"]]=d
  elif st=="utility_frozen":preW=d["projector_sha"]
  elif st=="wake_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="wake_debt_forecast":
   assert forecast is None and end==50257 and d["projector_sha"]==data_sha256(W);forecast=d
  elif st=="probe_recovery":
   k=(d["phase"],d["source"]);assert k not in R;R[k]=d
  elif st=="panel" and d["tag"]in ("training_probe-0","training_probe-1"):
   k=(int(d["tag"][-1]),d["key"]);assert k not in source_panels;source_panels[k]=d
  elif st in ("sleep_pre_source_inventory","sleep_wake_source_inventory","sleep_inverse_inventory"):
   assert st not in inventory;inventory[st]=d
  elif st=="inverse_calibration":
   assert d["source"]not in C;C[d["source"]]=d
  elif st=="inverse_actual_read":A.append(d)
  elif st=="panel"and d["tag"]in ("post",*modes):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=d
  elif st=="inverse_native_result":assert result is None;result=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"]=="sensory"and t["postwake_train_ticks"]==0 and result and forecast and len(R)==len(source_panels)==36 and len(payload)==18 and len(P)==90
 keys=sorted(payload);assert set(R)==set(source_panels)=={(p,k)for p in (0,1)for k in keys}
 X0={};X1={}
 for (ph,k),r in R.items():
  p=source_panels[ph,k];g=payload[k];pair=paired[r["acquired_pair"]]
  assert pair["pair_id"]==g["credit"]["pair_id"]and pair["lesson_id"].split("-",2)[2]==k and g["actual_target"][0]==r["target"]and r["authority"]==bool(selected(p) is not None)
  rank=p["ranks"][0]if p["ranks"]else None
  if r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ":
   assert selected(p)==g["row"] and rank and rank["position"]==0 and rank["eventful"]
   z=dec(r["feature"]);assert z.shape==(516,)and r["feature_digest"]==dig(z)==rank["feature_sha256"]and r["score_sha"]==rank["score_f32_sha256"] and r["projector_sha"]==(preW if ph==0 else forecast["projector_sha"])
   (X0 if ph==0 else X1)[k]=z.astype(np.float64)
  else:assert r["status"]=="UNAVAILABLE_ACTUAL_ONSET"and r["feature"] is None
 for ph,x in (("pre",X0),("wake",X1)):
  a=inventory["sleep_"+ph+"_source_inventory"];assert a["qualified"]==18 and a["available"]==sorted(x)and a["unavailable"]==sorted(set(keys)-set(x))
 K=sorted(set(X0)&set(X1));groups=[int(k.split("-")[1])for k in K];K=[k for k in K if groups.count(int(k.split("-")[1]))>=2];n=len(K);I=np.arange(n)
 assert set(C)==set(K)==set(inventory["sleep_inverse_inventory"]["sources"])
 rowbank={};source_match={}
 if n:
  X=np.stack([X0[k]for k in K]);Y=np.stack([X1[k]for k in K]);D=X-Y;y=np.array([payload[k]["actual_target"][0]for k in K])
  alphas=np.array([0.,.25,.5,1.]);M=np.stack([margin(score(W,Y+a*D),y)for a in alphas]);best=M.argmax(0);best=np.where(M[best,I]>M[0]+1e-4,best,0)
  for j,k in enumerate(K):
   r=C[k];a,b=(R[p,k]for p in (0,1));assert r["row"]==payload[k]["row"]and r["target"]==y[j]and r["row"]not in rowbank
   assert a["feature"]["sha256"]==r["pre_feature_sha"]and b["feature"]["sha256"]==r["post_feature_sha"]
   assert r["alpha"]==alphas[best[j]]and np.max(np.abs(M[:,j]-r["margins"]))<1e-10
   delta=D[j]*alphas[best[j]];assert np.array_equal(dec(r["delta"]),delta.astype(np.float32))
   group=[i for i,s in enumerate(K)if s.split("-")[1]==k.split("-")[1]];wrong=group[(group.index(j)+1)%len(group)]
   v=D[wrong];vn=np.linalg.norm(v);sham=v*np.linalg.norm(delta)/vn if vn else np.zeros_like(v)
   assert r["wrong_source"]==K[wrong]and np.max(np.abs(dec(r["wrong"])-sham.astype(np.float32)))<=1e-8
   rowbank[r["row"]]=r
   source_match[k]=dict(row=r["row"],alpha=r["alpha"],source_delta_l2=float(np.linalg.norm(D[j])),source_before=float(M[0,j]),source_after=float(M[best[j],j]))
 assert sorted(rowbank)==inventory["sleep_inverse_inventory"]["rows"]
 screen={}
 for r in A:
  mode=r["mode"];sid=r["source"];row=r["row"];p=P[mode,sid];base=P["post",sid]
  assert mode in modes[:-1]and r["position"]==0 and r["current_fact"]and r["eventful"] and selected(p)==selected(base)==row
  q=rowbank[row];assert q["source"]==r["calibration_source"]and q["alpha"]==r["alpha"]
  delta=dec(q["wrong"])if mode=="wrong_source"else dec(q["delta"])*(-1 if mode=="opposite"else 1)
  assert np.array_equal(delta,dec(r["delta"]))and np.array_equal(dec(r["base"])+delta,dec(r["actual"]))
  screen.setdefault((mode,sid),[]).append(r)
 records=[];mx=0.;corrected=0;fallback=0
 for (mode,k),p in P.items():
  b=P["post",k];assert p["owner_after"]==b["owner_after"]==result["owner"]and p["sidecar_after"]==b["sidecar_after"]
  if mode=="stock_repeat":assert all(p[f]==b[f]for f in ("actual","ranks","events","receipts","scoped","owner_after","sidecar_after"))
  for rank in p["ranks"]:
   if not rank["eventful"]:continue
   pos=rank["position"];features=[dec(e["read"])for e in p["events"]if e["stage"]=="decoder_component"and e["pos"]==pos]
   got=[x for x in features if dig(x)==rank["feature_sha256"]];assert len(got)==1
   raw=base64.b64decode(rank["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rank["score_f32_sha256"]
   S=score(W,got[0][None,:].astype(np.float64))[0];observed=np.frombuffer(raw,np.float32);err=float(np.max(np.abs(S-observed)));mx=max(mx,err);assert err<3e-5 and int(observed.argmax())==rank["winner"]
   if pos==0 and mode in modes[:-1]:
    matches=[r for r in screen.get((mode,k),[])if dig(dec(r["actual"]))==rank["feature_sha256"]]
    if selected(p) in rowbank:
     assert matches and b["ranks"][0]["eventful"] and all(dig(dec(r["base"]))==b["ranks"][0]["feature_sha256"]for r in matches)
     corrected+=1
    else:
     assert not matches and rank["feature_sha256"]==b["ranks"][0]["feature_sha256"] and rank["score_f32_sha256"]==b["ranks"][0]["score_f32_sha256"];fallback+=1
  ok=p["actual"]["decision_ids"]==p["expected"] and p["actual"]["learned_eos"]and p["actual"]["eventless_decisions"]==0
  assert bool(ok)==bool(p["exact"])
  records.append(dict(mode=mode,key=k,exact=bool(p["exact"]),first=bool(p["ranks"]and p["ranks"][0]["eventful"]and p["ranks"][0]["winner"]==p["ranks"][0]["target"]),EOS=bool(p["actual"]["learned_eos"]),eval_ticks=p["actual"]["physical_ticks"]))
 summary={}
 for mode in ("post",*modes):
  q=[r for r in records if r["mode"]==mode];assert len(q)==18
  summary["stock"if mode=="post"else mode]=dict(exact=sum(r["exact"]for r in q),first=sum(r["first"]for r in q),EOS=sum(r["EOS"]for r in q),eval_ticks=sum(r["eval_ticks"]for r in q))
 assert summary==result["modes"]==t["inverse_modes"]
 return dict(status="INDEPENDENT_Y144_NATIVE_SLEEP_INVERSE_PASS",seed=t["seed"],raw_sha256=H.hexdigest(),actual_source_pairs=n,pre_available=len(X0),wake_available=len(X1),actual_read_corrections=len(A),verified_actual_first_reads=corrected,exact_missing_source_fallback=fallback,max_full_score_error=mx,source_calibration=source_match,summary=summary,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["summary"],r["actual_source_pairs"],r["max_full_score_error"])
if __name__=="__main__":main()
