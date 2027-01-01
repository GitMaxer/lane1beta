import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from qualified_read import Binding,Bank,Record,build_record,CPUScoreLease,freeze,restore,pack
from qualified_read.bank import seal
from qualified_read.score import raw_sha
from selected_archive import selected
from diagnose_split import dec
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);rev=raw_sha(W);owner=object();ep=(1,2)
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 v=json.loads((ROOT/"y161"/f"{seed}.json").read_text());assert rev==v["final_weight_sha"]
 expected=json.loads((ROOT/"y178"/"actual.json").read_text());R=next(d for d in expected if d["seed"]==seed);by={d["wrapper"]:d for d in R["actual_read_proofs"]}
 selected_modes={d["source"]:d["selected"]for d in v["source_records"]};rows=[];raw=[];bindings={}
 for d in selected(man,rec,lambda d:d["stage"]=="inverse_calibration"):
  k=d["source"];binding=Binding(d["row"],k,d["post_feature_sha"],hashlib.sha256((k+":"+str(d["row"])).encode()).hexdigest());bindings[k]=binding
  x=dec(d["delta"]);r=build_record(binding,x,selected_modes[k]);rows.append(r)
  p=pack(binding,x,"fp32");h=hashlib.sha256(x.tobytes()).hexdigest();raw.append(Record(binding,p,None,h,True,seal(binding,p.digest,h,True)))
 bank=Bank(owner,rev,ep,rows);assert bank.payload_bytes==payload and len(rows)==36
 full=Bank(owner,rev,ep,raw)
 packed_data,h=freeze(bank,owner,rev,ep);raw_data,h0=freeze(full,owner,rev,ep)
 owner2=object();restored=restore(packed_data,h,owner2,rev,ep,bindings.values())
 assert freeze(restored,owner2,rev,ep)==(packed_data,h)and restored.payload_bytes==payload
 for p in bindings.values():
  x,e,ex=bank.lookup(owner,rev,ep,p);xx,ee,exx=restored.lookup(owner2,rev,ep,p);assert x.tobytes()==xx.tobytes()and e==ee and ex==exx
  assert restored.lookup(owner,rev,ep,p)is None
 bank.close();full.close()
 lease=CPUScoreLease(owner2,W,list(range(W.shape[1])),rev,ep,restored);proof=[]
 for key,source,base,decoded,err,exact,orig_winner,orig in Q:
  r=lease.score(owner2,W,rev,ep,bindings[source],base);assert r is not None and r.allowed and r.certificate["tight_cert"] and r.matmuls==1 and int(r.scores.argmax())==orig_winner
  score_sha=hashlib.sha256(r.scores.numpy().tobytes()).hexdigest();read_sha=hashlib.sha256(r.read.numpy().tobytes()).hexdigest();assert score_sha==by[key]["score_sha"] and read_sha==by[key]["read_sha"]
  proof.append(dict(wrapper=key,source=source,winner=orig_winner,score_sha=score_sha,read_sha=read_sha))
 lease.close()
 timing=[]
 for _ in range(7):
  t=time.perf_counter_ns();d=restore(packed_data,h,owner2,rev,ep,bindings.values());timing.append((time.perf_counter_ns()-t)/1e6);d.close()
 restored.close()
 return dict(seed=seed,raw_sha256=v["raw_sha256"],W_sha=rev,source_rows=len(rows),packed_payload_bytes=payload,packed_snapshot_bytes=len(packed_data),all_fp32_snapshot_bytes=len(raw_data),packed_snapshot_sha=h,all_fp32_snapshot_sha=h0,restore_median_ms=float(np.median(timing)),actual_read_proofs=proof,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print({k:v for k,v in r.items()if k!="actual_read_proofs"})
if __name__=="__main__":main()
