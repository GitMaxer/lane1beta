"""Actual archived source and read validation of the portable package."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y171"))
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from qualified_read import Binding,Bank,build_record,CPUScoreLease
from qualified_read.score import raw_sha
from selected_archive import selected
from diagnose_split import dec
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);rev=raw_sha(W);owner=object();ep=(1,)
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 v=json.loads((ROOT/"y161"/f"{seed}.json").read_text());assert rev==v["final_weight_sha"]
 expected=json.loads((ROOT/"y172"/"actual.json").read_text());R=next(d for d in expected if d["seed"]==seed);by={d["wrapper"]:d for d in R["rows"]}
 choices={d["source"]:d["selected"]for d in v["source_records"]};rows=[];bindings={}
 for d in selected(man,rec,lambda d:d["stage"]=="inverse_calibration"):
  k=d["source"];binding=Binding(d["row"],k,d["post_feature_sha"],hashlib.sha256((k+":"+str(d["row"])).encode()).hexdigest());bindings[k]=binding
  rows.append(build_record(binding,dec(d["delta"]),choices[k]))
 bank=Bank(owner,rev,ep,rows);assert bank.payload_bytes==payload and len(rows)==36
 lease=CPUScoreLease(owner,W,list(range(W.shape[1])),rev,ep,bank);proof=[]
 for key,source,base,decoded,err,exact,orig_winner,orig in Q:
  binding=bindings[source];assert lease.score(owner,W,rev,(2,),binding,base)is None
  result=lease.score(owner,W,rev,ep,binding,base);assert result is not None
  reference=base+decoded;score=reference@W
  assert result.allowed and result.certificate["tight_cert"] and result.matmuls==1 and result.exact==exact
  assert result.read.numpy().tobytes()==reference.numpy().tobytes() and result.scores.numpy().tobytes()==score.numpy().tobytes()
  ref=by[key];assert ref["winner"]==int(result.scores.argmax())==orig_winner and ref["global_cert"]==result.certificate["global_cert"]
  assert abs(ref["tight_min_slack"]-result.certificate["tight_min_slack"])<1e-10
  proof.append(dict(wrapper=key,source=source,winner=orig_winner,score_sha=hashlib.sha256(result.scores.numpy().tobytes()).hexdigest(),read_sha=hashlib.sha256(result.read.numpy().tobytes()).hexdigest(),exact=exact,matmuls=result.matmuls,tight_slack=result.certificate["tight_min_slack"]))
 lease.close();assert lease.score(owner,W,rev,ep,bindings[source],base)is None;bank.close()
 return dict(seed=seed,raw_sha256=v["raw_sha256"],W_sha=rev,payload_bytes=payload,source_rows=len(rows),actual_reads=proof,all_actual_portable_parity=True,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print(r["seed"],len(r["actual_reads"]),r["payload_bytes"],sum(v["matmuls"]for v in r["actual_reads"]),min(v["tight_slack"]for v in r["actual_reads"]))
if __name__=="__main__":main()
