"""Independent integer construction and actual archived chart identities."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def audit():
    prior=json.load((p.parent/"y33"/"geometry.json").open());q=json.load((p.parent/"y33"/"audit.json").open());results=json.load((p/"geometry48.json").open())
    # Euler criterion independent of the candidate's square-residue set.
    h=np.empty((24,24),dtype=np.int8);h[0]=1;h[1:,0]=-1
    for i in range(23):
        for j in range(23):
            h[i+1,j+1]=1 if i==j else 1 if pow((i-j)%23,11,23)==1 else -1
    for i in range(24):
        for j in range(24):assert sum(int(a)*int(b)for a,b in zip(h[i],h[j]))==(24 if i==j else 0)
    out=[]
    for r,res in zip(prior,results):
        assert r["raw_sha256"]==res["raw_sha256"]
        audit_path=p.parent/"y24"/"evidence"/(Path(r["raw"]).stem+".audit.json")
        assert json.load(audit_path.open())["raw_sha256"]==r["raw_sha256"]
        maxerr=0.;allv=[]
        for rec,d in zip(r["source_receipts"],res["descriptors"]):
            raw=base64.b64decode(rec["frame_f32_b64"],validate=True);assert sha(raw)==rec["frame_sha256"]==d["descriptor"]["original_frame_sha"]
            F=np.frombuffer(raw,np.float32).reshape(24,64);extra=np.zeros((24,64),np.float32)
            for i in range(24):
                for j in range(24):
                    extra[i,j]=sum(float(F[k,j])*int(h[i,k])for k in range(24))/np.sqrt(24.)
            X=np.concatenate((F,extra));assert sha(X.tobytes())==d["frame48_sha"] and d["descriptor"]["signs_sha"]==sha(h.tobytes())
            U=X.astype(np.float64);U/=np.linalg.norm(U,axis=1,keepdims=True)
            G=U@U.T;maxerr=max(maxerr,float(np.max(np.abs(np.abs(G[:24,24:])-1/np.sqrt(24.)))))
            assert np.max(np.abs(G[24:,24:]-np.eye(24)))<1e-6
            allv.append(U)
        U=np.concatenate(allv);G=U@U.T;i,j=np.triu_indices(len(U),1);v=G[i,j];same=i//48==j//48
        m=res["metrics"]["paley"]
        assert abs(np.abs(v[same]).max()-m["same_abs_max"])<1e-12 and abs(np.abs(v[~same]).max()-m["cross_abs_max"])<1e-12 and abs(np.mean(v*v)-m["mean_squared_gram"])<1e-12
        out.append(dict(raw=r["raw"],raw_sha256=r["raw_sha256"],anchors=len(allv),exact_prior_axes=24*len(allv),exact_new_axes=24*len(allv),max_unbiased_abs_error=maxerr))
    return dict(status="INDEPENDENT_Y48_PALEY_FRAME_PASS",integer_orthogonality_checks=576,owners=out,execution_permitted=False)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);v=a.parse_args();d=audit()
    with v.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(d)
