"""Actual source calibration and complete portable read pipeline parity."""
import argparse,hashlib,importlib.util,json,sys,time,tracemalloc,gc
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from qualified_read import Binding,SourcePair,calibrate,calibrate_bank,CPUScoreLease
from qualified_read.score import raw_sha
from selected_archive import selected
from diagnose_split import dec
def run(seed,reps):
 W,Q,payload=mod.load(seed,include_original=True);rev=raw_sha(W);owner=object();ep=(1,)
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 v=json.loads((ROOT/"y161"/f"{seed}.json").read_text());assert rev==v["final_weight_sha"]
 expected=json.loads((ROOT/"y176"/"actual.json").read_text());R=next(d for d in expected if d["seed"]==seed);by={d["wrapper"]:d for d in R["actual_reads"]}
 selected_modes={d["source"]:d["selected"]for d in v["source_records"]};P={};C={}
 for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")):
  if d["stage"]=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  else:
   k=d["source"];p=d["phase"];assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[p,k]=d
 assert len(P)==72 and len(C)==36
 pairs=[];bindings={}
 for k in sorted(C):
  r=C[k];a,b=P["pre",k],P["post",k]
  assert a["row"]==b["row"]==r["row"] and a["target"]==b["target"] and a["positions"]["0"]["feature"]["sha256"]==r["pre_feature_sha"]and b["positions"]["0"]["feature"]["sha256"]==r["post_feature_sha"]
  binding=Binding(r["row"],k,r["post_feature_sha"],hashlib.sha256((k+":"+str(r["row"])).encode()).hexdigest());bindings[k]=binding
  pairs.append(SourcePair(binding,int(r["target"]),dec(a["positions"]["0"]["feature"]),dec(b["positions"]["0"]["feature"])))
 correction,alpha,m,uncertain=calibrate(W.numpy(),pairs)
 q,a,mm,_=calibrate(W.numpy(),pairs,block=4096,direct=True)
 assert correction.tobytes()==q.tobytes()and np.array_equal(alpha,a)
 records=[]
 for i,p in enumerate(pairs):
  r=C[p.binding.source];old=dec(r["delta"]);assert correction[i].tobytes()==old.tobytes()and alpha[i]==r["alpha"]
  err=float(np.max(np.abs(m[:,i]-r["margins"])));assert err<1e-10
  records.append(dict(source=p.binding.source,alpha=float(alpha[i]),delta_sha=hashlib.sha256(correction[i].tobytes()).hexdigest(),margin_max_error=err))
 bank,report,fallback=calibrate_bank(owner,W,rev,ep,pairs);assert bank.payload_bytes==payload and fallback==uncertain
 for r,p in zip(report,pairs):
  k=p.binding.source;assert r["source"]==k and r["delta_sha"]==hashlib.sha256(dec(C[k]["delta"]).tobytes()).hexdigest()
  assert r["mode"]==("signed_zero"if not np.count_nonzero(dec(C[k]["delta"]))else selected_modes[k])
  assert bank.lookup(owner,rev,(2,),p.binding)is None
 lease=CPUScoreLease(owner,W,list(range(W.shape[1])),rev,ep,bank);proof=[]
 for key,source,base,decoded,err,exact,orig_winner,orig in Q:
  r=lease.score(owner,W,rev,ep,bindings[source],base);assert r is not None and r.allowed and r.certificate["tight_cert"] and r.matmuls==1 and int(r.scores.argmax())==orig_winner
  h=hashlib.sha256(r.scores.numpy().tobytes()).hexdigest();rh=hashlib.sha256(r.read.numpy().tobytes()).hexdigest();assert h==by[key]["score_sha"] and rh==by[key]["read_sha"]
  proof.append(dict(wrapper=key,source=source,winner=orig_winner,score_sha=h,read_sha=rh))
 lease.close();bank.close()
 times={"direct":[],"affine":[]};peaks={}
 for i in range(reps):
  for mode in ("direct","affine")if i%2==0 else("affine","direct"):
   gc.collect();t=time.perf_counter_ns();calibrate(W.numpy(),pairs,block=4096 if mode=="direct"else 1024,direct=mode=="direct");times[mode].append((time.perf_counter_ns()-t)/1e6)
 for mode in times:
  gc.collect();tracemalloc.start();calibrate(W.numpy(),pairs,block=4096 if mode=="direct"else 1024,direct=mode=="direct");_,peaks[mode]=tracemalloc.get_traced_memory();tracemalloc.stop()
 return dict(seed=seed,raw_sha256=v["raw_sha256"],W_sha=rev,payload_bytes=payload,source_records=records,source_ambiguous_fallback=uncertain,actual_read_proofs=proof,times_ms=times,median_ms={k:float(np.median(v))for k,v in times.items()},peak_python_bytes=peaks,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--reps",type=int,default=5);a=p.parse_args();torch.set_num_threads(1);R=[run(s,a.reps)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print(r["seed"],len(r["source_records"]),r["source_ambiguous_fallback"],max(x["margin_max_error"]for x in r["source_records"]),len(r["actual_read_proofs"]),r["median_ms"],r["peak_python_bytes"])
if __name__=="__main__":main()
