"""Actual archived source correction packing parity, not native authority."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y145"))
from dataset import load
from geometry import decompose
from packed_bank import Binding,PackedBank,pack
from quantize import encode
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def run(manifest,receipt,pairs,chain,joint_path,codec_path):
 d=load(manifest,receipt,pairs,chain);J=json.loads(joint_path.read_text());C=json.loads(codec_path.read_text())
 assert J["status"]=="EXACT_ORTHOGONAL_SHARED_LOCAL_DRIFT_DIAGNOSTIC"and C["status"]=="EXACT_COMPACT_SOURCE_CORRECTION_PARITY_DIAGNOSTIC"and J["raw_sha256"]==C["raw_sha256"]==d["raw_sha256"]and J["final_weight_sha"]==C["final_weight_sha"]==d["final_weight_sha"]
 P,R,_,_=decompose(d["X"]-d["Y"],d["gsrc"]);keys=d["keys"];by={q["source"]:q for q in J["source_records"]};codes={q["source"]:q for q in C["source_codecs"]}
 owner=object();rev=d["final_weight_sha"];epochs=(1,);entries=[];original={};qmeta={};checks=[]
 for i,k in enumerate(keys):
  a,b=by[k]["choices"]["joint"];v=(a*P[i]+b*R[i]).astype(np.float32)
  p=d["R"]["post",k][0]
  # Binding from actual prior source receipt, NOT a currently issued native permit.
  binding=Binding(p["row"],k,p["positions"]["0"]["feature"]["sha256"],sh({"row":p["row"],"source":k,"target":p["target"],"acquired_pair":p["acquired_pair"]}))
  mode=codes[k]["selected"];e=pack(binding,v,mode)
  m=codes[k]["metadata"][mode];q,ref=encode(v,mode)
  assert e.body_bytes()==m["payload_bytes"]==ref["payload_bytes"]and hashlib.sha256(e.payload).hexdigest()==ref["encoded_sha256"]==m["encoded_sha256"]and e.error_bound==m["error_bound"]==ref["error_bound"]and np.array_equal(e.decode(),q)
  entries.append(e);original[binding]=q;qmeta[binding]=m
 bank=PackedBank(owner,rev,epochs,entries,max_records=36)
 for e in entries:
  value=bank.lookup(owner,rev,epochs,e.binding);assert value is not None and np.array_equal(value[0],original[e.binding])and value[1]==qmeta[e.binding]["error_bound"]
  assert bank.lookup(object(),rev,epochs,e.binding)is None and bank.lookup(owner,"0"*64,epochs,e.binding)is None and bank.lookup(owner,rev,(2,),e.binding)is None
  checks.append(dict(row=e.binding.row,source=e.binding.source,mode=e.mode,bytes=e.body_bytes(),payload_sha256=hashlib.sha256(e.payload).hexdigest(),error_bound=e.error_bound))
 size=bank.payload_bytes;assert size==C["metrics"]["mixed"]["payload_bytes"];bank.close();assert bank.payload_bytes==0
 return dict(status="EXACT_ACTUAL_ARCHIVED_MIXED_STORAGE_PARITY",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=rev,rows=len(entries),exact_payload_count=len(checks),payload_bytes=size,checks=checks,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("joint",type=Path);p.add_argument("codec",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain,a.joint,a.codec)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["exact_payload_count"],r["payload_bytes"])
if __name__=="__main__":main()
