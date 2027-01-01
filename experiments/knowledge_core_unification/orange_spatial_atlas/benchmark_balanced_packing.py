"""A05: same A04 seeds paired + untouched new independent seeds."""
from pathlib import Path
import json
import numpy as np
from .benchmark_geometry import points
from .learned_spectrum import Metric,fit,spectrum
from .retentive_weights import protections,calibrate_retentive

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run():
    rows=[]
    for seed in (*range(7401,7413),*range(7501,7513)):
        rng=np.random.default_rng(seed);B=rng.normal(size=(4,4));A=.75*np.eye(4)+B.T@B/3
        true=Metric(A,1.2,11);f1,f2=points(rng,256),points(rng,256);c1,c2=points(rng,128),points(rng,128);h1,h2=points(rng,512),points(rng,512)
        fy=np.clip(true.similarity(f1,f2)*np.exp(rng.normal(0,.025,256)),1e-10,1.);cy=true.similarity(c1,c2);hy=true.similarity(h1,h2);m=fit(f1,f2,fy)
        for layout in ("local","mixed","dense"):
            g=spectrum(m,seed+10000,layout);P=protections(g.omega);target=P.sum(1)*2048
            for name in ("float","prior","balanced"):
                w,info=calibrate_retentive(g,f1,f2,fy,c1,c2,cy,packed=name!="float",balanced=name=="balanced")
                delta=float((P@w.weights-P.sum(1)/32).min())
                assert delta>=-1e-10
                if name!="float":
                    count=(w.weights*65536).astype(int);assert count.sum()==65536 and np.all(count==w.weights*65536) and np.all(P@count>=target)
                rows.append(dict(seed=seed,layout=layout,mode=name,held=rmse(w.kernel(h1,h2),hy),
                    cal=rmse(w.kernel(c1,c2),cy),min_delta=delta,selected=info[0]["choice"],method=info[0]["method"],
                    refused=info[0]["refused"],weight_bytes=256 if name=="float" else 64))
    summary={}
    for cohort,lo,hi in (("paired",7401,7413),("fresh",7501,7513)):
        for layout in ("local","mixed","dense"):
            for name in ("float","prior","balanced"):
                z=[r for r in rows if lo<=r["seed"]<hi and r["layout"]==layout and r["mode"]==name]
                summary[f"{cohort}/{layout}/{name}"]=dict(held=float(np.mean([r["held"]for r in z])),
                    uniform=sum(r["selected"]=="uniform"for r in z),balanced=sum(r["method"]=="balanced"for r in z),refused=sum(r["refused"]for r in z))
    return dict(scope="authored stationarity, exact integer compact metadata guard",rows=rows,summary=summary)

if __name__=="__main__":
    d=run();Path(__file__).with_name("A05_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
