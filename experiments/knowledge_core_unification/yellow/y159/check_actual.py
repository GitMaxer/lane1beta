"""Portable candidate parity on independently qualified actual source observations."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y145"))
from dataset import load
from experiments.knowledge_core_unification.yellow.y159.calibration import SourceObservation,build_source_bank
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def run(manifest,receipt,pairs,chain,joint,codec,storage):
 d=load(manifest,receipt,pairs,chain);J=json.loads(joint.read_text());C=json.loads(codec.read_text());S=json.loads(storage.read_text())
 assert J["raw_sha256"]==C["raw_sha256"]==S["raw_sha256"]==d["raw_sha256"]and J["final_weight_sha"]==C["final_weight_sha"]==S["final_weight_sha"]==d["final_weight_sha"]
 keys=d["keys"];joint_by={v["source"]:v for v in J["source_records"]};codec_by={v["source"]:v for v in C["source_codecs"]};by={v["source"]:v for v in S["checks"]};rows=[]
 for i,k in enumerate(keys):
  r=d["R"]["post",k][0]
  binding=Binding(r["row"],k,r["positions"]["0"]["feature"]["sha256"],sh({"row":r["row"],"source":k,"target":r["target"],"acquired_pair":r["acquired_pair"]}))
  rows.append(SourceObservation(binding,int(k.split("-")[1]),int(r["target"][0]),d["X"][i],d["Y"][i]))
 owner=object();rev=d["final_weight_sha"];epochs=(1,)
 bank,report=build_source_bank(d["W"].numpy(),rows,owner,rev,epochs)
 for x,obs in zip(report,rows):
  k=x["source"];assert k==obs.binding.source and x["coefficients"]==joint_by[k]["choices"]["joint"]
  assert x["mode"]==codec_by[k]["selected"]==by[k]["mode"] and x["payload_sha256"]==by[k]["payload_sha256"] and x["error_bound"]==by[k]["error_bound"] and x["payload_bytes"]==by[k]["bytes"] and x["source_certified"]
  assert bank.lookup(owner,rev,epochs,obs.binding)is not None and bank.lookup(owner,rev,(2,),obs.binding)is None
 payload=bank.payload_bytes;assert payload==S["payload_bytes"]==C["metrics"]["mixed"]["payload_bytes"];bank.close();assert bank.payload_bytes==0
 return dict(status="EXACT_Y159_PORTABLE_SOURCE_PACKAGE_PARITY",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=rev,source_rows=len(rows),all_coefficients_codec_payload_exact=True,payload_bytes=payload,records=report,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("joint",type=Path);p.add_argument("codec",type=Path);p.add_argument("storage",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain,a.joint,a.codec,a.storage)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["source_rows"],r["payload_bytes"])
if __name__=="__main__":main()
