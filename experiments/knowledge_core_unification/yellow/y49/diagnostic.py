"""Actual evolving-state detached utility line-search over represented local steps."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from selection import margins
from scalar_certificate import cap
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
                results={mode:cap(S,y,D,mode)for mode in ("floor","fraction","no_cross")}
                # Independent grid feasibility of exact full-rival floor; all
                # candidate modes retain all original positive ONSET probes.
                m=margins(S,y)
                for mode,v in results.items():
                    floor=np.minimum(m,.05)if mode=="floor"else .8*m if mode=="fraction"else np.zeros_like(m)
                    probe=margins(S+v["cap"]*D,y)
                    assert np.max(np.maximum(floor[m>0]-probe[m>0],0.))<1e-10 if (m>0).any()else True
                    if v["cap"]<1-1e-8:
                        above=min(1.,v["cap"]+1e-6);next_m=margins(S+above*D,y)
                        assert np.any(next_m[m>0]<floor[m>0]+1e-10)
                records.append(dict(lesson_id=d["lesson_id"],role=d["role"],caps=results,execution_permitted=False))
                S+=D
        elif st=="terminal":terminal=d
    assert terminal["status"]=="COMPLETE"and records
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=seed,arm=arm,n=len(records),records=records,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[analyze(path)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:
        r=x["records"];print(x["raw"],len(r),[(m,sum(v["caps"][m]["feasible_quarter"]for v in r),sum(v["caps"][m]["feasible_half"]for v in r),sum(v["caps"][m]["cap"]<1e-8 for v in r))for m in ("floor","fraction","no_cross")])
if __name__=="__main__":main()
