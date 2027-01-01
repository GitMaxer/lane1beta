"""Actual archived two-owner full-vocabulary calibration benchmark."""
import argparse,itertools,json,sys,time,tracemalloc
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y145"))
from dataset import load,score,margin
from geometry import decompose
from block_calibrate import margins,choose
A=(0.,.25,.5,1.)
def direct(W,Q,parts,G,y):
 if len(parts)==1:
  return np.stack([margin(score(W,Q+g[0]*parts[0]),y)for g in G])
 S=score(W,Q);D=[score(W,x)for x in parts]
 return np.stack([margin(S+sum(a*z for a,z in zip(g,D)),y)for g in G])
def timed(f):
 tracemalloc.start();st=time.perf_counter();v=f();dt=time.perf_counter()-st;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
 return v,dt,peak
def run(manifest,receipt,pairs,chain,proof):
 d=load(manifest,receipt,pairs,chain);J=json.loads(proof.read_text())
 assert J["raw_sha256"]==d["raw_sha256"]and J["final_weight_sha"]==d["final_weight_sha"]
 W=d["W"];Q=d["Y"];D=d["X"]-Q;p,r,_,_=decompose(D,d["gsrc"]);keys=d["keys"];y=np.array([d["R"]["post",k][0]["target"][0]for k in keys]);prior={q["source"]:q for q in J["source_records"]}
 out={}
 for name,parts,G in (("coupled",(D,),tuple((a,)for a in A)),("joint",(p,r),tuple(itertools.product(A,repeat=2)))):
  F={"direct":lambda:direct(W,Q,parts,G,y)}
  for block in (512,1024,4096):F[str(block)]=(lambda b=block:margins(W.numpy(),Q,parts,G,y,block=b))
  ref=F["direct"]();ids=choose(ref,G,parts);choices=[G[int(i)]for i in ids]
  for i,k in enumerate(keys):
   original=prior[k]["choices"][name]
   assert list(choices[i])==([original[0]]if name=="coupled"else original)
  samples={k:[]for k in F};peaks={k:[]for k in F};err={k:0. for k in F}
  order=list(F)
  for rep in range(3):
   for k in (order if rep%2==0 else list(reversed(order))):
    v,dt,peak=timed(F[k]);e=float(np.max(np.abs(v-ref)));err[k]=max(err[k],e)
    assert e<1e-10 and np.array_equal(choose(v,G,parts),ids)
    samples[k].append(dt);peaks[k].append(peak)
  out[name]=dict(source_count=len(keys),vocabulary=50257,candidates=len(G),products_direct=len(G)if name=="coupled"else 3,products_blockwise=1+len(parts),max_margin_error=err,median_s={k:float(np.median(v))for k,v in samples.items()},peak_tracemalloc_bytes={k:max(v)for k,v in peaks.items()},raw_times=samples,raw_peaks=peaks,all_source_coefficients_equal=True,chosen=choices)
 return dict(status="EXACT_BLOCKWISE_CURRENT_SOURCE_CALIBRATION_BENCHMARK",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=d["final_weight_sha"],results=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("joint_proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain,a.joint_proof)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],json.dumps({k:{q:v[q]for q in ("median_s","peak_tracemalloc_bytes","max_margin_error")}for k,v in r["results"].items()},sort_keys=True))
if __name__=="__main__":main()
