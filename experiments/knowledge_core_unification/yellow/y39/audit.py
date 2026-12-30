"""Independent actual W score-mode decomposition check against qualified raw."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def check(path,ref):
    H=hashlib.sha256();hist={};snap=None
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="margin_guard"and d["role"]=="ONSET"and snap is None:hist[d["lesson_id"].split("-",2)[2]]=(decode(d["feature"]),d["target"])
        elif d["stage"]=="risk_snapshot":snap=d
    assert H.hexdigest()==ref["raw_sha256"] and len(hist)==36 and snap
    old=[v[0][384:512]for k,v in sorted(hist.items())if int(k.split("-")[1])<2]
    c=sum(old);c/=np.linalg.norm(c);assert np.max(np.abs(c-ref["common_direction"]))<1e-12
    a=np.roll(c,1);a-=float(a@c)*c;a/=np.linalg.norm(a);W={x["token"]:decode(x["weight"])for x in snap["candidate_columns"]};n=0;counts={}
    for sid,(x,y)in sorted(hist.items()):
        p=x[384:512];res=p-(p@c)*c;sr=p-(p@a)*a;r=np.linalg.norm(res);u=np.linalg.norm(p)
        variants=dict(baseline=p,remove_common=res,uniform_energy=p*r/u,orthogonal_sham=sr*r/np.linalg.norm(sr),remove_common_unit=res*u/r,zero_pop=np.zeros_like(p))
        original={t:float(x@v)for t,v in W.items()};m0=original[y]-max(s for t,s in original.items()if t!=y)
        assert abs(m0-snap["risk"][sid]["margin"])<1e-10
        for mode,block in variants.items():
            z=x.copy();z[384:512]=block;scores={t:float(z@v)for t,v in W.items()};margin=scores[y]-max(s for t,s in scores.items()if t!=y)
            for tag in ("all","earlier"if int(sid.split("-")[1])<2 else "later"):
                k=(mode,tag);lst=counts.setdefault(k,[0,0,0,0,0.]);lst[0]+=1;lst[1]+=margin>0;lst[2]+=m0>0 and margin<=0;lst[3]+=m0<=0 and margin>0;lst[4]+=margin
            n+=1
    for (mode,tag),v in counts.items():
        d=ref["metrics"][mode][tag]
        assert v[:4]==[d["n"],d["positive"],d["lost_positive"],d["recovered"]] and abs(v[4]/v[0]-d["mean"])<1e-10
    return dict(raw=path.name,actual_probe_modes=n,raw_sha256=H.hexdigest(),independent_earlier_direction=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--results",nargs="+",type=Path,required=True);p.add_argument("--raw",nargs="+",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    refs={r["raw"]:r for f in a.results for r in json.load(f.open())};rows=[check(x,refs[x.name])for x in a.raw]
    assert len(rows)==len(refs)
    with a.out.open("x")as f:json.dump(dict(status="INDEPENDENT_Y39_MODE_DIAGNOSTIC_PASS",rows=rows,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
