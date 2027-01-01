"""Source-only low-rank correction packing, exact per-row certificate/fallback."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y145"),str(ROOT/"y146")]
from dataset import load
from geometry import decompose
from quantize import encode,evaluate,upper_norm
RANKS=(0,2,4,8,12,16,24,36)
def pack(D,rank,U,s,V):
 n,d=D.shape;assert 0<=rank<=min(n,d)
 B=V[:rank].astype(np.float16);C=(U[:,:rank]*s[:rank]).astype(np.float16)
 assert np.isfinite(B).all()and np.isfinite(C).all()
 recovered=C.astype(np.float32)@B.astype(np.float32)if rank else np.zeros_like(D,dtype=np.float32)
 assert np.isfinite(recovered).all()
 meta=[dict(error_bound=float(upper_norm(recovered[i].astype(np.float64)-D[i].astype(np.float64))),payload_bytes=2*rank+8,mode="factor")for i in range(n)]
 return recovered,meta,B,C
def run(manifest,receipt,pairs,chain,joint,codec):
 d=load(manifest,receipt,pairs,chain);J=json.loads(joint.read_text());C=json.loads(codec.read_text())
 assert J["raw_sha256"]==C["raw_sha256"]==d["raw_sha256"]and J["final_weight_sha"]==C["final_weight_sha"]==d["final_weight_sha"]
 keys=d["keys"];P,R,_,_=decompose(d["X"]-d["Y"],d["gsrc"]);by={q["source"]:q for q in J["source_records"]};codes={q["source"]:q for q in C["source_codecs"]}
 D=np.stack([(a*P[i]+b*R[i]).astype(np.float32)for i,k in enumerate(keys)for a,b in [by[k]["choices"]["joint"]]])
 orig=[encode(D[i],codes[k]["selected"])for i,k in enumerate(keys)];q_direct=np.stack([q for q,m in orig]);m_direct=[m for q,m in orig]
 for i,k in enumerate(keys):assert m_direct[i]==codes[k]["metadata"][codes[k]["selected"]]
 W=d["W"];wn=np.empty(50257,np.float64)
 for lo in range(0,50257,4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 source=d["Y"];source_direct=evaluate(W,source,D,q_direct,m_direct,wn)
 idx=[d["source_rows"][d["P"]["B",k]["row"]]for k in d["held"]];assert all(d["P"]["B",k]["row"]==d["P"]["rehearsal",k]["row"]for k in d["held"]);idx=np.array(idx)
 direct=evaluate(W,d["A"],D[idx],q_direct[idx],[m_direct[i]for i in idx],wn)
 assert int(direct["verified"].sum())==C["metrics"]["mixed"]["held_certified"] and int((direct["w"]==direct["w0"]).sum())==C["metrics"]["mixed"]["held_empirical"]
 U,s,V=np.linalg.svd(D.astype(np.float64),full_matrices=False);results={};details=[]
 for rank in RANKS:
  q,m,B,A=pack(D,rank,U,s,V);ev=evaluate(W,source,D,q,m,wn);take=np.array([bool(ev["verified"][i]and m[i]["payload_bytes"]<m_direct[i]["payload_bytes"])for i in range(len(keys))])
  chosen=np.where(take[:,None],q,q_direct);meta=[m[i]if take[i]else m_direct[i]for i in range(len(keys))]
  qev=evaluate(W,source,D,chosen,meta,wn);assert np.all(qev["verified"]|~take)
  h=evaluate(W,d["A"],D[idx],chosen[idx],[meta[i]for i in idx],wn)
  size=sum(r["payload_bytes"]for r in meta)+(B.nbytes if take.any()else 0)
  results[str(rank)]=dict(rank=rank,source_factor_rows=int(take.sum()),payload_bytes=int(size),basis_bytes=int(B.nbytes if take.any()else 0),source_certified=int(qev["verified"].sum()),source_empirical=int((qev["w"]==qev["w0"]).sum()),held_certified=int(h["verified"].sum()),held_empirical=int((h["w"]==h["w0"]).sum()),held_correct=int((h["w"]==d["target"]).sum()),basis_sha256=hashlib.sha256(B.tobytes()).hexdigest(),source_energy_fraction=float(np.sum(s[:rank]**2)/max(np.sum(s**2),np.finfo(float).tiny)))
  details.extend(dict(rank=rank,source=k,encoded_factor=bool(take[i]),error_bound=meta[i]["error_bound"],source_certified=bool(qev["verified"][i]),payload_bytes=meta[i]["payload_bytes"])for i,k in enumerate(keys))
 best=min(results.values(),key=lambda x:(x["payload_bytes"],x["rank"]))
 return dict(status="EXACT_Y162_SOURCE_FACTOR_STORAGE_DIAGNOSTIC",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=d["final_weight_sha"],direct_payload_bytes=sum(r["payload_bytes"]for r in m_direct),direct_held_certified=int(direct["verified"].sum()),direct_held_empirical=int((direct["w"]==direct["w0"]).sum()),results=results,selected_rank=best["rank"],selected=best,details=details,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("joint",type=Path);p.add_argument("codec",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain,a.joint,a.codec)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["direct_payload_bytes"],r["selected"],{k:{m:v[m]for m in ("source_factor_rows","payload_bytes","held_certified","held_empirical")}for k,v in r["results"].items()})
if __name__=="__main__":main()
