"""Actual archived stable Q8 anchors, conditional extension vs axis reuse."""
import argparse,base64,hashlib,json
from pathlib import Path
from itertools import combinations
import numpy as np
from anchored_frame import frame,VERSION,make_descriptor,read_descriptor
from octonion_extension import action
def arr(d):
    x=base64.b64decode(d["b64"],validate=True);assert hashlib.sha256(x).hexdigest()==d["sha256"]
    return np.frombuffer(x,dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()
def anchors(path):
    h=hashlib.sha256();out={};count=0
    with path.open("rb")as f:
        for line in f:
            h.update(line);r=json.loads(line)
            if r["stage"]=="relation_cleanup"and r["source_proposal"]and r["event_leaf"]["training"]:
                d=r["event_leaf"];key=tuple(d["stable_key"]);a=arr(d["anchor"]);count+=1
                if key in out:assert out[key].tobytes()==a.tobytes()
                else:out[key]=a
    assert len(out)==9
    return out,count,h.hexdigest()
def metrics(codes,count):
    X=np.concatenate(codes).astype(np.float64);X/=np.linalg.norm(X,axis=1,keepdims=True)
    G=X@X.T;i,j=np.triu_indices(len(X),1);S=G[i,j];same=i//count==j//count;cross=~same
    rank=np.linalg.matrix_rank(X,tol=1e-6);welch=(len(X)-24)/(24*(len(X)-1))
    return dict(vectors=len(X),rank=int(rank),same_pairs=int(same.sum()),same_abs_max=float(np.abs(S[same]).max()),same_near_collision=int((np.abs(S[same])>.999).sum()),cross_abs_max=float(np.abs(S[cross]).max()),cross_near_collision=int((np.abs(S[cross])>.999).sum()),mean_squared_gram=float(np.mean(S*S)),welch_bound=welch,welch_gap=float(np.mean(S*S)-welch))
def evaluate(path):
    bank,n,h=anchors(path);result={"raw":path.name,"raw_sha256":h,"actual_anchor_observations":n,"distinct_anchors":len(bank),"version":VERSION,"geometry":{},"perturbation":{}}
    source=[]
    for key,a in sorted(bank.items()):
        F,meta=frame(a,key);descriptor,check=make_descriptor(a,key);assert check.tobytes()==F.tobytes() and read_descriptor(a,key,descriptor).tobytes()==F.tobytes();source.append((key,a,F,meta))
    for k in (8,12,16,24):
        result["geometry"][str(k)]={"conditional_frame":metrics([F[:k]for _,a,F,_ in source],k),"reuse8":metrics([np.stack([action(a,i%8)for i in range(k)])for _,a,F,_ in source],k)}
    for sigma in (1e-5,1e-4,1e-3,1e-2):
        rng=np.random.default_rng(20261230);cos=[];oldcos=[];changes=0;total=0;pinned_cos=[];pinned_rejected=0
        for key,a,F,meta in source:
            x=a.copy();x[:24]+=rng.normal(0,sigma,size=24).astype(np.float32);x/=np.linalg.norm(x.astype(np.float64))
            G,records=frame(x,key)
            vals=np.sum(F.astype(np.float64)*G.astype(np.float64),axis=1)/(np.linalg.norm(F.astype(np.float64),axis=1)*np.linalg.norm(G.astype(np.float64),axis=1))
            oldcos.extend(vals[:8]);cos.extend(vals[8:]);changes+=sum(r["pivot"]!=m["pivot"]for r,m in zip(records,meta));total+=len(records)
            try:
                H,_=frame(x,key,pivots=[m["pivot"]for m in meta]);pv=np.sum(F.astype(np.float64)*H.astype(np.float64),axis=1)/(np.linalg.norm(F.astype(np.float64),axis=1)*np.linalg.norm(H.astype(np.float64),axis=1));pinned_cos.extend(pv[8:])
            except ValueError:pinned_rejected+=1
        result["perturbation"][str(sigma)]=dict(extra_mean_cosine=float(np.mean(cos)),extra_min_cosine=float(np.min(cos)),original_mean_cosine=float(np.mean(oldcos)),pivot_changes=changes,extra_axes=total,pinned_extra_mean_cosine=float(np.mean(pinned_cos))if pinned_cos else None,pinned_extra_min_cosine=float(np.min(pinned_cos))if pinned_cos else None,pinned_rejected_anchors=pinned_rejected,pinned_accepted_axes=len(pinned_cos))
    result["minimum_candidate_residual"]=min(m["residual_norm"]for _,_,_,records in source for m in records);result["original_q8_exact_axes"]=72
    result["source_receipts"]=[dict(key=list(key),anchor_sha256=hashlib.sha256(a.tobytes()).hexdigest(),anchor_f32_b64=base64.b64encode(a.tobytes()).decode(),frame_sha256=hashlib.sha256(F.tobytes()).hexdigest(),frame_f32_b64=base64.b64encode(F.tobytes()).decode(),pivots=meta)for key,a,F,meta in source]
    result["execution_permitted"]=False;return result
p=argparse.ArgumentParser();p.add_argument("raw",nargs=2,type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
out=[evaluate(f)for f in a.raw]
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(json.dumps([{k:v for k,v in x.items()if k!="source_receipts"}for x in out],indent=2))
