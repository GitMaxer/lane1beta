"""Actual archived Y33 charts; detached geometry and synthetic noise only."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
from paley_frame import extend
def decode(r):
    raw=base64.b64decode(r["frame_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["frame_sha256"]
    return np.frombuffer(raw,np.float32).reshape(24,64).copy()
def nrm(X):return X/np.linalg.norm(X,axis=1,keepdims=True)
def metrics(X,seed):
    U=nrm(X.reshape(-1,64).astype(np.float64));n=len(U);G=U@U.T;i,j=np.triu_indices(n,1);same=i//48==j//48;v=G[i,j]
    # Prospective fixed random perturbation of existing actual axes, not real native read trajectories.
    rng=np.random.default_rng(seed);queries={}
    for sigma in (.01,.05,.10,.20):
        V=U.copy();V[:,:24]+=rng.normal(0,sigma,size=(n,24));V=nrm(V)
        pred=(V@U.T).argmax(1);true=np.arange(n)
        local=np.stack([(V[g:g+48]@U[g:g+48].T).argmax(1)for g in range(0,n,48)]).reshape(-1)
        queries[str(sigma)]=dict(global_exact=int((pred==true).sum()),within_source_exact=int((local==true%48).sum()),n=n)
    return dict(n=n,rank=int(np.linalg.matrix_rank(U,tol=1e-6)),same_abs_max=float(np.abs(v[same]).max()),same_near_collision=int((np.abs(v[same])>.95).sum()),cross_abs_max=float(np.abs(v[~same]).max()),mean_squared_gram=float(np.mean(v*v)),welch_lower=(n-24)/(24*(n-1)),noise_queries=queries)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    prior=Path(__file__).resolve().parents[1]/"y33"/"geometry.json";results=[]
    for owner_i,r in enumerate(json.load(prior.open())):
        frames={"paley":[],"reuse24":[],"random_basis":[]};dsc=[]
        for i,rec in enumerate(r["source_receipts"]):
            F=decode(rec);key=json.dumps(rec["key"],ensure_ascii=False,separators=(",",":")).encode();keysha=hashlib.sha256(key).hexdigest()
            d,X=extend(F,keysha);assert X[:24].tobytes()==F.tobytes()
            frames["paley"].append(X);frames["reuse24"].append(np.concatenate((F,F)))
            rng=np.random.default_rng(4800+i);Q,_=np.linalg.qr(rng.normal(size=(24,24)))
            extra=np.zeros((24,64),np.float32);extra[:,:24]=(Q@F[:,:24].astype(np.float64)).astype(np.float32)
            frames["random_basis"].append(np.concatenate((F,extra)))
            dsc.append(dict(key=rec["key"],descriptor=vars(d),frame48_sha=hashlib.sha256(X.tobytes()).hexdigest()))
        result={k:metrics(np.stack(v),48001)for k,v in frames.items()}
        assert abs(result["paley"]["same_abs_max"]-1/np.sqrt(24.))<1e-6 and result["paley"]["same_near_collision"]==0 and abs(result["paley"]["mean_squared_gram"]-result["paley"]["welch_lower"])<1e-12
        results.append(dict(raw=r["raw"],raw_sha256=r["raw_sha256"],original24_axis_byte_exact=24*len(dsc),descriptors=dsc,metrics=result,execution_permitted=False))
    with a.out.open("x")as f:json.dump(results,f,indent=2,sort_keys=True);f.write("\n")
    for x in results:print(x["raw"],[(k,v["same_abs_max"],v["cross_abs_max"],v["noise_queries"]["0.1"])for k,v in x["metrics"].items()])
if __name__=="__main__":main()
