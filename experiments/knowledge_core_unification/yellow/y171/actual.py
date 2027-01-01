"""Exact actual Y143 W and wrapper replay, no native hook."""
import argparse,base64,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128"),str(ROOT/"y167")]
from diagnose_split import sha,dec
from selected_archive import selected
from packed_only import Bank,build_record
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding
from ziwago.organism.trainer_handoff import data_sha256
from score_once import colnorm,decision
def load(seed,include_original=False):
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".inverse.json").read_text());v=json.loads((ROOT/"y161"/f"{seed}.json").read_text())
 assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS"and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]==v["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;n=0;last=None;C={};A={};P={}
 def want(d):return d["stage"]in("full_projector_chunk","projector_chain_anchor","relation_token_result","margin_guard","writer","inverse_calibration")or(d["stage"]=="inverse_actual_read"and d["mode"]=="source_calibrated")or(d["stage"]=="panel"and d["tag"]=="source_calibrated")
 for d in selected(man,rec,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"]and pending is None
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
  elif st=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  elif st=="inverse_actual_read":A.setdefault(d["source"],[]).append(d)
  elif st=="panel"and d["tag"]=="source_calibrated":assert d["key"]not in P;P[d["key"]]=d
 assert n==proof["chain_updates"]and pending is None and last==sha(W.numpy())==v["final_weight_sha"]and len(C)==len(A)==len(P)==36
 choices={d["source"]:d["selected"]for d in v["source_records"]};owner=object();rev=v["final_weight_sha"];ep=(1,);rows=[];bindings={}
 for k,d in C.items():
  b=Binding(d["row"],k,d["post_feature_sha"],hashlib.sha256((k+":"+str(d["row"])).encode()).hexdigest());bindings[k]=b
  rows.append(build_record(b,dec(d["delta"]),choices[k]))
 bank=Bank(owner,rev,ep,rows);queries=[]
 for k,p in P.items():
  rank=p["ranks"][0];matches=[a for a in A[k]if data_sha256(torch.from_numpy(dec(a["actual"])))==rank["feature_sha256"]];assert matches
  a=matches[0];source=a["calibration_source"];b=bindings[source];assert a["row"]==b.row
  base=torch.from_numpy(dec(a["base"]));orig=torch.from_numpy(dec(a["delta"]));assert np.array_equal(orig.numpy(),dec(C[source]["delta"]))
  full=(base+orig)@W;assert sha(full.numpy())==rank["score_f32_sha256"]
  d,err,exact=bank.lookup(owner,rev,ep,b);queries.append((k,source,base,torch.from_numpy(d.copy()),err,exact,int(rank["winner"]))+((orig,)if include_original else ()))
 return W,queries,bank.payload_bytes
def run(seed,reps):
 W,Q,payload=load(seed);wn=colnorm(W);checks=[]
 for k,s,b,d,e,x,orig_winner in Q:
  r,a,p=decision(b,d,e,x,W,wn);rr,aa,pp=decision(b,d,e,x,W,wn,duplicate=True)
  assert torch.equal(r,rr) and torch.equal(a,aa) and all(p[k]==pp[k]for k in p if k!="matmuls")
  winner=int(a.argmax());assert not p["allowed"]or winner==orig_winner
  checks.append(dict(wrapper=k,source=s,original_winner=orig_winner,winner=winner,score_sha=sha(a.numpy()),**p))
 def trial(dup):
  t0=time.perf_counter_ns()
  for k,s,b,d,e,x,w in Q:decision(b,d,e,x,W,wn,duplicate=dup)
  return (time.perf_counter_ns()-t0)/1e6
 times={"duplicate":[],"single":[]}
 for i in range(reps):
  for key in ("duplicate","single")if i%2==0 else("single","duplicate"):times[key].append(trial(key=="duplicate"))
 return dict(seed=seed,payload_bytes=payload,checks=checks,timings=times,median_ms={k:float(np.median(v))for k,v in times.items()},duplicate_matmuls=2*len(Q),single_matmuls=sum(v["matmuls"]for v in checks),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--reps",type=int,default=5);a=p.parse_args();torch.set_num_threads(1)
 R=[run(seed,a.reps)for seed in (3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print(r["seed"],r["median_ms"],r["duplicate_matmuls"],r["single_matmuls"],sum(q["allowed"]for q in r["checks"]))
if __name__=="__main__":main()
