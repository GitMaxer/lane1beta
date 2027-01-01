"""Portable transition-only source calibration parity on original archives."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from selected_archive import selected
from diagnose_split import dec
from qualified_read import Binding,SourcePair,CPUScoreLease
from qualified_read.score import raw_sha
from transition import calibrate_transition_bank
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 C={};P={}
 for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")):
  if d["stage"]=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  else:assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[d["phase"],d["source"]]=d
 assert len(C)==36 and len(P)==72
 pairs=[];bindings={}
 for k in sorted(C):
  pre,post=P["pre",k],P["post",k];c=C[k]
  assert pre["row"]==post["row"]==c["row"] and pre["target"]==post["target"] and pre["target"][0]==c["target"]
  assert pre["positions"]["0"]["feature"]["sha256"]==c["pre_feature_sha"] and post["positions"]["0"]["feature"]["sha256"]==c["post_feature_sha"]
  b=Binding(c["row"],k,c["post_feature_sha"],hashlib.sha256((k+":"+str(c["row"])).encode()).hexdigest());bindings[k]=b
  pairs.append(SourcePair(b,int(c["target"]),dec(pre["positions"]["0"]["feature"]),dec(post["positions"]["0"]["feature"])))
 owner=object();rev=raw_sha(W);ep=(1,);bank,report=calibrate_transition_bank(owner,W,rev,ep,pairs)
 ref=next(r for r in json.loads((ROOT/"y204"/"actual.json").read_text())if r["seed"]==seed)["results"]["transition_grid"];expected={r["source"]:r for r in ref["records"]};assert bank.payload_bytes==ref["payload"]
 for r in report:
  q=expected[r["source"]];p=next(x for x in pairs if x.binding.source==r["source"]);d=p.prior.astype(np.float64)-p.current.astype(np.float64)
  for a,l,h in zip(q["alpha"],(0,128,384,512),(128,384,512,516)):d[l:h]*=a
  assert r["alpha"]==q["alpha"] and r["codec"]==q["codec"]and r["delta_sha"]==hashlib.sha256(d.astype(np.float32).tobytes()).hexdigest() and r["family"]==q["family"] and abs(r["source_margin"]-q["represented_new"])<1e-10
 lease=CPUScoreLease(owner,W,list(range(W.shape[1])),rev,ep,bank);proof=[];wr={r["wrapper"]:r for r in ref["wrappers"]}
 for key,k,b,d,e,x,w,orig in Q:
  r=lease.score(owner,W,rev,ep,bindings[k],b);assert r is not None and r.allowed==wr[key]["numeric_allowed"] and r.exact==wr[key]["numeric_exact"] and int(r.scores.argmax())==wr[key]["packed_winner"]
  proof.append(dict(wrapper=key,winner=int(r.scores.argmax()),score_sha=hashlib.sha256(r.scores.numpy().tobytes()).hexdigest(),read_sha=hashlib.sha256(r.read.numpy().tobytes()).hexdigest()))
 lease.close();size=bank.payload_bytes;bank.close();return dict(seed=seed,records=report,actual_fixed_wrapper_proofs=proof,payload=size,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 for x in r:print(x["seed"],len(x["records"]),len(x["actual_fixed_wrapper_proofs"]),x["payload"])
if __name__=="__main__":main()
