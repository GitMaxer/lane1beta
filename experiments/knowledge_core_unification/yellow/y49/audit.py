"""Actual evolving-state detached utility line-search over represented local steps."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from selection import margins

torch.set_num_threads(1)
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert sha(raw)==r["sha256"]
    return np.frombuffer(raw,np.float32).reshape(r["shape"]).astype(np.float64)
def analyze(path):
    H=hashlib.sha256();hist={};last=None;snapshot=None;records=[]
    for l in path.open("rb"):
        H.update(l);d=json.loads(l);st=d["stage"]
        if st=="start":seed=d["seed"];arm=d["arm"]
        elif st=="relation_token_result":last=d
        elif st=="risk_snapshot":
            snapshot=d;ids=[c["token"]for c in d["candidate_columns"]];sources=sorted(hist);X=np.stack([hist[s][0]for s in sources]);y=np.array([ids.index(hist[s][1])for s in sources])
            W=np.stack([decode(c["weight"])for c in d["candidate_columns"]],axis=1);S=X@W;actual0=S.copy();assert np.max(np.abs(margins(S,y)-[d["risk"][s]["margin"]for s in sources]))<1e-10
        elif st=="margin_guard":
            sid=d["lesson_id"].split("-",2)[2];w=int(d["lesson_id"].split("-")[0][4:]);pos=0 if d["role"]=="ONSET"else 1
            if w<=6:
                if pos==0:hist[sid]=(decode(d["feature"]),d["target"])
            else:
                assert snapshot is not None and last["source"]==sid and last["pos"]==pos and last["eventful"]
                raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
                val=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(val),dim=0);e[d["target"]]+=1.
                assert sha(e.numpy().tobytes())==d["native_error_sha"]
                z=decode(d["projected"]);x=decode(d["feature"]);g=d["gain"];ev=e.numpy()[ids].astype(np.float64)
                D=g*np.outer(X@z,ev);current=val[ids].astype(np.float64);ct=ids.index(d["target"]);cur_delta=g*float(x@z)*ev
                m=margins(S,y);positive=m>0;results={}
                for mode in ("floor","fraction","no_cross"):
                    floor=np.minimum(m,.05)if mode=="floor"else .8*m if mode=="fraction"else np.zeros_like(m)
                    def feasible(a):
                        # direct source/rival difference, not analytic candidate cap
                        return all(float((S[i,y[i]]-S[i,j])-floor[i])+a*float(D[i,y[i]]-D[i,j])>=0. for i in np.flatnonzero(positive)for j in range(len(ids))if j!=y[i])
                    if feasible(1.):v=1.
                    else:
                        lo,hi=0.,1.
                        for _ in range(50):
                            mid=(lo+hi)/2
                            if feasible(mid):lo=mid
                            else:hi=mid
                        v=lo
                    results[mode]=v
                records.append(dict(lesson_id=d["lesson_id"],role=d["role"],caps=results,execution_permitted=False))
                S+=D
        elif st=="terminal":terminal=d
    assert terminal["status"]=="COMPLETE"and records
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=seed,arm=arm,n=len(records),records=records,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("result",type=Path);p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    refs={r["raw"]:r for r in json.load(a.result.open())};rows=[];max_error=0.
    for path in a.raw:
        x=analyze(path);r=refs[x["raw"]];assert x["raw_sha256"]==r["raw_sha256"]and len(x["records"])==len(r["records"])
        for v,z in zip(x["records"],r["records"]):
            assert v["lesson_id"]==z["lesson_id"]
            for mode in v["caps"]:
                error=abs(v["caps"][mode]-z["caps"][mode]["cap"]);max_error=max(max_error,error);assert error<2e-8
        rows.append(dict(raw=x["raw"],raw_sha256=x["raw_sha256"],independent_bisection_checks=3*len(x["records"])))
    assert len(rows)==len(refs)
    with a.out.open("x")as f:json.dump(dict(status="INDEPENDENT_Y49_SCALAR_CERTIFICATE_PASS",rows=rows,max_cap_error=max_error,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
    print(max_error)
if __name__=="__main__":main()
