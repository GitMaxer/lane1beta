"""Actual native coupled read correction, packed CPU FP32 score diagnostic."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import sha,dec
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding,pack,upper_norm
CODECS=("int4","int8","fp16","fp32")
def want(d):
 return d["stage"]in ("full_projector_chunk","projector_chain_anchor","relation_token_result","margin_guard","writer","paired_source_probe","inverse_calibration","terminal")or(d["stage"]=="inverse_actual_read"and d["mode"]=="source_calibrated")or(d["stage"]=="panel"and d["tag"]=="source_calibrated")
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def dig(x):return data_sha256(torch.from_numpy(x))
def read_top(W,x):
 score=(torch.from_numpy(np.ascontiguousarray(x,np.float32))@W).numpy();assert score.shape==(50257,)and np.isfinite(score).all()
 w=int(score.argmax());t=float(score[w]);s=score.copy();s[w]=-np.inf
 return score,w,t-float(s.max())
def certified(W,wn,x,orig,e):
 q=e.decode();x=np.asarray(x,np.float32);orig=np.asarray(orig,np.float32)
 z=(x+q).astype(np.float32);z0=(x+orig).astype(np.float32)
 err=e.error_bound
 eps=np.finfo(np.float32).eps;gamma=len(x)*eps/(1.-len(x)*eps)
 radius=float(np.nextafter((err+eps*(2*upper_norm(x.astype(np.float64))+upper_norm(orig.astype(np.float64))+upper_norm(q.astype(np.float64))))*(1+2048*np.finfo(np.float64).eps),np.inf))
 real=float(np.linalg.norm(z.astype(np.float64)-z0.astype(np.float64)));assert real<=radius+1e-12
 S,w,m=read_top(W,z);S0,w0,m0=read_top(W,z0)
 # Full CPU FP32 product model: sum of absolute product error bounded
 # by gamma_d ||x|| ||w||. FMA only improves this. Not a TF32 guarantee.
 dot=gamma*(upper_norm(z.astype(np.float64))+upper_norm(z0.astype(np.float64)))
 b=float((radius+dot)*(wn[w]+wn.max())+1e-8)
 max_error=float(np.max(np.abs(S.astype(np.float64)-S0.astype(np.float64))))
 assert max_error<=(radius+dot)*wn.max()+1e-6
 cert=m>b
 assert not cert or w==w0
 return dict(certified=bool(cert),winner=w,full_winner=w0,margin=m,full_margin=m0,bound=b,max_score_error=max_error,read_error=real,payload_bytes=e.body_bytes(),codec=e.mode,exact_fallback=e.mode=="fp32"and np.array_equal(z,z0),score_full=S0)
def run(manifest,receipt,proof_path):
 rec=json.loads(receipt.read_text());proof=json.loads(proof_path.read_text())
 assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS"and rec["raw_sha256"]==proof["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;n=0;last=None;t=None;R={};C={};A={};P={}
 for d in selected(manifest,receipt,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="paired_source_probe"and d["phase"]=="post":
   k=d["source"];assert k not in R and d["authority"]and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"
   v=d["positions"]["0"];x=dec(v["feature"]);assert v["feature_digest"]==dig(x)and d["projector_sha"]==data_sha256(W)
   R[k]=(d,x)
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
  elif st=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  elif st=="inverse_actual_read":A.setdefault(d["source"],[]).append(d)
  elif st=="panel"and d["tag"]=="source_calibrated":assert d["key"]not in P;P[d["key"]]=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and n==proof["chain_updates"]and pending is None and last==sha(W.numpy()) and len(R)==len(C)==len(P)==len(A)==36 and set(R)==set(C)
 wn=np.empty(50257,np.float64)
 for lo in range(0,50257,4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 entries={};source_records=[];uniform={}
 for k in sorted(C):
  r=C[k];a,x=R[k];delta=dec(r["delta"])
  assert r["row"]==a["row"]and r["post_feature_sha"]==a["positions"]["0"]["feature"]["sha256"]
  b=Binding(r["row"],k,r["post_feature_sha"],sh({"row":a["row"],"source":k,"target":a["target"],"acquired_pair":a["acquired_pair"]}))
  candidates=[pack(b,delta,m)for m in CODECS]
  vals=[certified(W,wn,x,delta,e)for e in candidates]
  pick=next((i for i,v in enumerate(vals)if v["certified"]),3)
  entries[k]=candidates[pick]
  for e in candidates:uniform[k,e.mode]=e
  source_records.append(dict(source=k,row=r["row"],selected=candidates[pick].mode,source_certified=vals[pick]["certified"],source_exact_fallback=vals[pick]["exact_fallback"],payload_bytes=candidates[pick].body_bytes(),modes={m:{q:v[q]for q in ("certified","winner","full_winner","margin","bound","payload_bytes")}for m,v in zip(CODECS,vals)}))
 records=[];mx=0.;metrics={}
 for k,p in P.items():
  rank=p["ranks"][0];assert rank["eventful"]and rank["position"]==0
  matches=[r for r in A[k]if dig(dec(r["actual"]))==rank["feature_sha256"]];assert matches
  a=matches[0];source=a["calibration_source"];assert C[source]["row"]==a["row"]and np.array_equal(dec(a["delta"]),dec(C[source]["delta"]))
  base=dec(a["base"]);delta=dec(a["delta"]);z=(base+delta).astype(np.float32);assert np.array_equal(z,dec(a["actual"]))
  observed=np.frombuffer(base64.b64decode(rank["score_f32_b64"],validate=True),np.float32)
  assert sha(observed)==rank["score_f32_sha256"]
  for mode in (*CODECS,"mixed"):
   e=entries[source]if mode=="mixed"else uniform[source,mode];v=certified(W,wn,base,delta,e)
   error=float(np.max(np.abs(v.pop("score_full").astype(np.float64)-observed.astype(np.float64))));mx=max(mx,error);assert error<3e-5 and v["full_winner"]==rank["winner"]
   records.append(dict(wrapper=k,source=source,mode=mode,target=rank["target"],native_winner=rank["winner"],native_score_max_error=error,**v))
 for mode in (*CODECS,"mixed"):
  R0=[r for r in records if r["mode"]==mode];assert len(R0)==36
  metrics[mode]=dict(held_certified=sum(r["certified"]for r in R0),held_exact_fallback=sum(r["exact_fallback"]for r in R0),held_empirical=sum(r["winner"]==r["native_winner"]for r in R0),held_correct=sum(r["winner"]==r["target"]for r in R0),max_score_error=max(r["max_score_error"]for r in R0),payload_bytes=sum(e.body_bytes()for e in (entries.values()if mode=="mixed"else (uniform[k,mode]for k in C))))
 return dict(status="EXACT_Y161_NATIVE_COUPLED_CPU_FP32_CODEC_DIAGNOSTIC",seed=t["seed"],raw_sha256=rec["raw_sha256"],final_weight_sha=last,chain_updates=n,actual_native_score_max_error=mx,source_rows=36,source_selected={m:sum(e.mode==m for e in entries.values())for m in CODECS},metrics=metrics,source_records=source_records,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.proof)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["source_selected"],r["metrics"])
if __name__=="__main__":main()
