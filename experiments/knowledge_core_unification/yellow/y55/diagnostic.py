"""Frozen actual Y40 native readout population dose, no held-driven choice."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
def decode(r):
    b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
    return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def scores(r):
    b=base64.b64decode(r["score_f32_b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["score_f32_sha256"] and len(b)==50257*4 and r["eventful"]
    s=np.frombuffer(b,dtype=np.float32).astype(np.float64);assert int(s.argmax())==r["winner"];return s
def interval(z,s,y):
    # strict target > each rival; numerical diagnostic on actual float32 ends.
    a=z[y]-z;b=(s[y]-s)-a;keep=np.arange(len(z))!=y;a=a[keep];b=b[keep]
    lo=max(0.,float(np.max(-a[b>0]/b[b>0],initial=-np.inf)));hi=min(1.,float(np.min(-a[b<0]/b[b<0],initial=np.inf)))
    return (lo,hi)if lo<=hi and not np.any((b==0)&(a<=0)) else None
def run(path):
    H=hashlib.sha256();P={};F={};terminal=None
    for l in path.open("rb"):
        H.update(l);r=json.loads(l)
        if r["stage"]=="panel" and r["tag"]in ("B","stock_repeat","uniform_energy","zero_pop"):
            assert r["ranks"][0]["position"]==0 and not r["ranks"][0]["prefix"]
            P[r["tag"],r["key"]]=r
        if r["stage"]=="population_read" and r["eligible"] and r["onset"] and r["mode"]in ("stock_repeat","uniform_energy","zero_pop"):
            F[r["mode"],r["source"]]=r
        if r["stage"]=="terminal":terminal=r
    assert terminal["status"]=="COMPLETE" and len(P)==144 and len(F)==108
    results=[]
    for _,key in sorted(k for k in P if k[0]=="B"):
        b,u,z,t=[P[m,key]["ranks"][0]for m in ("B","uniform_energy","zero_pop","stock_repeat")]
        S,U,Z,T=map(scores,(b,u,z,t));y=b["target"];assert y==u["target"]==z["target"]==t["target"] and np.array_equal(S,T)
        p0=decode(F["stock_repeat",key]["actual_before"]);p1=decode(F["uniform_energy",key]["actual_before"]);p2=decode(F["zero_pop",key]["actual_before"])
        assert np.array_equal(p0,p1) and np.array_equal(p0,p2)
        q=decode(F["uniform_energy",key]["actual_after"]);qz=decode(F["zero_pop",key]["actual_after"]);assert np.array_equal(p0[:384],q[:384]) and np.array_equal(p0[512:],q[512:]) and np.all(qz[384:512]==0)
        g=float(np.linalg.norm(q[384:512])/np.linalg.norm(p0[384:512]));pred=Z+g*(S-Z)
        err=float(np.max(np.abs(pred-U)))
        # Report all; no fitted gain and never choose by held labels.
        doses={str(gain):dict(winner=int((Z+gain*(S-Z)).argmax()),target_margin=float((Z+gain*(S-Z))[y]-np.delete(Z+gain*(S-Z),y).max()))for gain in (0.,.25,.5,.75,1.)}
        results.append(dict(key=key,target=y,stock=b["winner"],zero=z["winner"],uniform=u["winner"],uniform_gain=g,uniform_predicted=int(pred.argmax()),uniform_max_abs_error=err,strict_interval=interval(Z,S,y),doses=doses,stock_complete=P["B",key]["exact"],zero_complete=P["zero_pop",key]["exact"]))
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=terminal["seed"],results=results,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[run(x)for x in a.raw]
    with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
    for x in R:
        r=x["results"];print(x["seed"],"uniform parity",sum(v["uniform"]==v["uniform_predicted"]for v in r),"max",max(v["uniform_max_abs_error"]for v in r),"range",[min(v["uniform_gain"]for v in r),max(v["uniform_gain"]for v in r)],"first",{k:sum(v["doses"][k]["winner"]==v["target"]for v in r)for k in r[0]["doses"]},"stock wrong EOS",sum(v["stock"]==50256 for v in r),"zero wrong EOS",sum(v["zero"]==50256 for v in r),"never",sum(v["strict_interval"] is None for v in r))
if __name__=="__main__":main()
