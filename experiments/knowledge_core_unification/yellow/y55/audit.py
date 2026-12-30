"""Independent direct grid check without using analytic interval implementation."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
def audit(path,expect):
    H=hashlib.sha256();R={}
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="panel" and d["tag"]in ("B","zero_pop"):
            r=d["ranks"][0];v=base64.b64decode(r["score_f32_b64"],validate=True)
            assert hashlib.sha256(v).hexdigest()==r["score_f32_sha256"]
            R[d["key"],d["tag"]]=np.frombuffer(v,np.float32).astype(np.float64)
    assert H.hexdigest()==expect["raw_sha256"] and len(R)==72
    total=0;good=0;maxdelta=0.
    for row in expect["results"]:
        s=R[row["key"],"B"];z=R[row["key"],"zero_pop"];y=row["target"];iv=row["strict_interval"]
        for i in range(101):
            g=i/100.;v=(1-g)*z+g*s;target=v[y];v[y]=-np.inf;margin=target-v.max();total+=1
            if iv is None:assert margin<=1e-10
            elif iv[0]+1e-10<g<iv[1]-1e-10:assert margin>0
            elif g<iv[0]-1e-10 or g>iv[1]+1e-10:assert margin<=1e-10
            if str(g)in row["doses"]:
                e=row["doses"][str(g)];maxdelta=max(maxdelta,abs(margin-e["target_margin"]));assert abs(margin-e["target_margin"])<1e-10
            good+=int(margin>0)
    return dict(seed=expect["seed"],direct_full_vocab_grid_checks=total,positive_grid=good,max_margin_delta=maxdelta,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--results",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=json.loads(a.results.read_text());out=[audit(p,r)for p,r in zip(a.raw,R)];assert len(out)==len(R)==len(a.raw)
    with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(out)
if __name__=="__main__":main()
