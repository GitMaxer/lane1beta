"""Independent native rank-one feature-block counterfactual verification."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,np.float32).reshape(r["shape"]).astype(np.float64)
def check(path,ref):
    H=hashlib.sha256();hist={};snapshot=None;latest=None;steps=[]
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="relation_token_result":latest=d
        elif d["stage"]=="risk_snapshot":snapshot=d
        elif d["stage"]=="margin_guard":
            sid=d["lesson_id"].split("-",2)[2];w=int(d["lesson_id"].split("-")[0][4:])
            if w<=6 and d["role"]=="ONSET":hist[sid]=(decode(d["feature"]),d["target"])
            elif w==7:
                assert latest["source"]==sid
                raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
                e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.
                assert hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"]
                ids=[r["token"]for r in snapshot["candidate_columns"]];steps.append((decode(d["projected"]),d["gain"],e.numpy()[ids].astype(np.float64)))
    assert H.hexdigest()==ref["raw_sha256"]and len(steps)==ref["actual_updates"]and len(hist)==36
    W=np.stack([decode(r["weight"])for r in snapshot["candidate_columns"]],axis=1)
    results={}
    for sid,(x,t)in sorted(hist.items()):
        y=ids.index(t);s=x@W;initial=float(s[y]-max(s[i]for i in range(len(s))if i!=y));actual=s.copy();no=s.copy();equal=s.copy()
        for z,g,e in steps:
            full=float(x@z);removed=float(x[:384]@z[:384]+x[512:]@z[512:]);norm=np.sqrt(np.sum(z[:384]**2)+np.sum(z[512:]**2))
            actual+=g*full*e;no+=g*removed*e;equal+=g*removed*(np.linalg.norm(z)/norm if norm else 0)*e
        for label,v in (("realized",actual),("no_population",no),("matched_no_population",equal)):
            m=float(v[y]-max(v[i]for i in range(len(v))if i!=y))
            a=results.setdefault(label,[0,0,0,0.]);a[0]+=m>0;a[1]+=initial>0 and m<=0;a[2]+=initial<=0 and m>0;a[3]+=m
    for label,v in results.items():
        d=ref["metrics"][label];assert v[:3]==[d["positive"],d["lost_positive"],d["recovered"]]and abs(v[3]/36-d["mean"])<1e-10
    return dict(raw=path.name,raw_sha256=H.hexdigest(),actual_updates=len(steps),independent_probe_modes=108)
def main():
    p=argparse.ArgumentParser();p.add_argument("result",type=Path);p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    refs={r["raw"]:r for r in json.load(a.result.open())};rows=[check(f,refs[f.name])for f in a.raw]
    assert len(rows)==len(refs)
    with a.out.open("x")as f:json.dump(dict(status="INDEPENDENT_Y41_BLOCK_CREDIT_PASS",rows=rows,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
