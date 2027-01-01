"""Compact source correction receipts and conservative represented score parity."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y145"))
from dataset import load,score
from geometry import decompose
MODES=("int4","int8","fp16","fp32")
# Positive squared sum over 516 terms; conservative allowance for
# FP64 subtraction, multiplication, accumulation, sqrt and metadata.
NORM_SAFETY=1.+2048*np.finfo(np.float64).eps
def upper_norm(x,axis=None):
 return np.nextafter(np.linalg.norm(x,axis=axis)*NORM_SAFETY,np.inf)
def encode(v,mode):
 x=np.asarray(v,dtype=np.float32);assert x.shape==(516,)and np.isfinite(x).all()
 if mode=="fp32":raw=x.tobytes();out=np.frombuffer(raw,np.float32).copy();scale=None
 elif mode=="fp16":raw=x.astype(np.float16).tobytes();out=np.frombuffer(raw,np.float16).astype(np.float32);scale=None
 else:
  assert mode in ("int4","int8")
  limit=7 if mode=="int4"else 127
  scale=np.float32(float(np.max(np.abs(x)))/limit) if np.any(x)else np.float32(1.)
  assert np.isfinite(scale)and scale>0
  codes=np.clip(np.rint(x.astype(np.float64)/float(scale)),-limit,limit).astype(np.int8)
  if mode=="int8":raw=codes.tobytes();decoded=np.frombuffer(raw,np.int8).copy();assert np.max(np.abs(decoded))<=127
  else:
   v=(codes+7).astype(np.uint8);raw=(v[0::2]|(v[1::2]<<4)).tobytes()
   a=np.frombuffer(raw,np.uint8);v=np.empty(516,np.uint8);v[0::2]=a&15;v[1::2]=a>>4
   assert np.all(v<=14);decoded=v.astype(np.int8)-7
  assert np.array_equal(decoded,codes)
  out=(decoded.astype(np.float32)*scale).astype(np.float32)
 assert np.isfinite(out).all()
 # Nextafter is a conservative float64 error metadata value for the represented row.
 error=float(upper_norm(out.astype(np.float64)-x.astype(np.float64)))
 return out,dict(mode=mode,payload_bytes=len(raw)+(4 if scale is not None else 0)+8,error_bound=error,scale=float(scale)if scale is not None else None,encoded_sha256=hashlib.sha256(raw).hexdigest())
def top(S):
 win=S.argmax(1);m=S[np.arange(len(S)),win].copy();q=S.copy();q[np.arange(len(S)),win]=-np.inf
 return win,m-q.max(1)
def evaluate(W,base,D,Q,meta,wn):
 # Native read additions are represented FP32; score exact represented vectors
 # in FP64 for the certificate rather than claiming FP32 GEMV bit equality.
 x=np.asarray(base,np.float32);z=(x+np.asarray(Q,np.float32)).astype(np.float32)
 z0=(x+np.asarray(D,np.float32)).astype(np.float32)
 errors=np.array([v["error_bound"]for v in meta])
 # conservative FP32 rounding for both elementwise additions
 eps=np.finfo(np.float32).eps
 bound_e=np.nextafter((errors+eps*(2*upper_norm(x.astype(np.float64),axis=1)+upper_norm(D.astype(np.float64),axis=1)+upper_norm(Q.astype(np.float64),axis=1)))*NORM_SAFETY,np.inf)
 actual_e=np.linalg.norm(z.astype(np.float64)-z0.astype(np.float64),axis=1);assert np.all(actual_e<=bound_e+1e-12)
 S=score(W,z.astype(np.float64));S0=score(W,z0.astype(np.float64));w,m=top(S);w0,m0=top(S0)
 # FP64 dot-product error guard, conservative for 516 terms.
 slack=1e-9+8*516*np.finfo(np.float64).eps*wn.max()*(np.linalg.norm(z.astype(np.float64),axis=1)+np.linalg.norm(z0.astype(np.float64),axis=1))
 b=bound_e*(wn[w]+wn.max())+slack;verified=m>b
 assert np.all(w[verified]==w0[verified])
 return dict(w=w,w0=w0,margin=m,margin0=m0,bound=b,verified=verified,error=actual_e)
def run(manifest,receipt,pairs,chain,proof_path):
 d=load(manifest,receipt,pairs,chain);J=json.loads(proof_path.read_text())
 assert J["status"]=="EXACT_ORTHOGONAL_SHARED_LOCAL_DRIFT_DIAGNOSTIC"and d["raw_sha256"]==J["raw_sha256"]and d["final_weight_sha"]==J["final_weight_sha"]
 keys=d["keys"];P,R,_,_=decompose(d["X"]-d["Y"],d["gsrc"]);by={q["source"]:q for q in J["source_records"]};assert set(by)==set(keys)
 D=np.stack([(np.array(by[k]["choices"]["joint"])[0]*P[i]+np.array(by[k]["choices"]["joint"])[1]*R[i]).astype(np.float32)for i,k in enumerate(keys)])
 W=d["W"];wn=np.empty(50257,np.float64)
 for lo in range(0,50257,4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 all_q={};all_meta={};source_eval={}
 for mode in MODES:
  rows=[encode(v,mode)for v in D];all_q[mode]=np.stack([v for v,r in rows]);all_meta[mode]=[r for v,r in rows]
  source_eval[mode]=evaluate(W,d["Y"],D,all_q[mode],all_meta[mode],wn)
 # smallest certified codec at source, full precision retained if none
 choose=[]
 for i in range(len(keys)):
  choose.append(next((m for m in MODES if source_eval[m]["verified"][i]),"fp32"))
 all_q["mixed"]=np.stack([all_q[m][i]for i,m in enumerate(choose)]);all_meta["mixed"]=[all_meta[m][i]for i,m in enumerate(choose)]
 source_eval["mixed"]=evaluate(W,d["Y"],D,all_q["mixed"],all_meta["mixed"],wn)
 idx=[]
 for k in d["held"]:
  row=d["P"]["B",k]["row"];assert row==d["P"]["rehearsal",k]["row"] and row in d["source_rows"];idx.append(d["source_rows"][row])
 idx=np.array(idx);metrics={};rec=[]
 for mode in (*MODES,"mixed"):
  e=evaluate(W,d["A"],D[idx],all_q[mode][idx],[all_meta[mode][i]for i in idx],wn)
  # The uncompressed mathematical candidate should preserve the recorded Y145
  # winner even after FP32 correction addition; verify independently.
  prior={(v["mode"],v["key"]):v for v in J["records"]}
  assert all(int(e["w0"][i])==prior["joint",k]["changed_winner"]for i,k in enumerate(d["held"]))
  metrics[mode]=dict(payload_bytes=sum(r["payload_bytes"]for r in all_meta[mode]),source_certified=int(source_eval[mode]["verified"].sum()),source_empirical=int((source_eval[mode]["w"]==source_eval[mode]["w0"]).sum()),held_certified=int(e["verified"].sum()),held_empirical=int((e["w"]==e["w0"]).sum()),held_correct=int((e["w"]==d["target"]).sum()),max_actual_read_error=float(e["error"].max()),max_margin_error=float(np.max(np.abs(e["margin"]-e["margin0"]))))
  rec.extend(dict(mode=mode,key=k,source=keys[idx[i]],codec=all_meta[mode][idx[i]]["mode"],winner=int(e["w"][i]),full_winner=int(e["w0"][i]),certified=bool(e["verified"][i]),margin=float(e["margin"][i]),bound=float(e["bound"][i]),actual_read_error=float(e["error"][i]))for i,k in enumerate(d["held"]))
 return dict(status="EXACT_COMPACT_SOURCE_CORRECTION_PARITY_DIAGNOSTIC",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=d["final_weight_sha"],max_column_norm=float(wn.max()),metrics=metrics,selected_codec_counts={m:choose.count(m)for m in MODES},source_codecs=[dict(source=k,selected=choose[i],metadata={m:all_meta[m][i]for m in MODES})for i,k in enumerate(keys)],records=rec,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("joint_proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain,a.joint_proof)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["selected_codec_counts"],json.dumps(r["metrics"],sort_keys=True))
if __name__=="__main__":main()
