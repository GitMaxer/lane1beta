"""A04: independent held panels, mass-retention Pareto and packing."""
from pathlib import Path
import json
import numpy as np
from .benchmark_geometry import points
from .learned_spectrum import Metric,fit,spectrum
from .weighted_spectrum import calibrate
from .retentive_weights import protections,calibrate_retentive

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run():
    rows=[]
    for seed in range(7401,7413):
        rng=np.random.default_rng(seed);B=rng.normal(size=(4,4));A=.75*np.eye(4)+B.T@B/3
        true=Metric(A,1.2,11);f1,f2=points(rng,256),points(rng,256);c1,c2=points(rng,128),points(rng,128);h1,h2=points(rng,512),points(rng,512)
        fy=np.clip(true.similarity(f1,f2)*np.exp(rng.normal(0,.025,256)),1e-10,1.);cy=true.similarity(c1,c2);hy=true.similarity(h1,h2)
        m=fit(f1,f2,fy)
        for layout in ("local","mixed","dense"):
            g=spectrum(m,seed+10000,layout);P=protections(g.omega);uniform=np.full(32,1/32);base=P@uniform
            for name in ("free","retentive","packed"):
                if name=="free":w,info=calibrate(g,f1,f2,fy,c1,c2,cy);selected=info[0][0];refused=0
                else:
                    w,info=calibrate_retentive(g,f1,f2,fy,c1,c2,cy,packed=name=="packed")
                    selected=info[0]["choice"];refused=info[0]["refused"]
                m0=P@w.weights;min_delta=float((m0-base).min())
                if name!="free":assert min_delta>=-1e-10
                rows.append(dict(seed=seed,layout=layout,mode=name,held=rmse(w.kernel(h1,h2),hy),
                    cal=rmse(w.kernel(c1,c2),cy),min_delta=min_delta,all_protected=bool(min_delta>=-1e-10),
                    x_mass=float(m0[0]),uniform_x_mass=float(base[0]),selected=selected,refused=refused,
                    chart_weight_bytes=64 if name=="packed" else 256))
    out={}
    for layout in ("local","mixed","dense"):
        for name in ("free","retentive","packed"):
            z=[r for r in rows if r["layout"]==layout and r["mode"]==name]
            out[f"{layout}/{name}"]={k:float(np.mean([r[k]for r in z]))for k in ("held","cal","min_delta","x_mass","uniform_x_mass")}
            out[f"{layout}/{name}"].update(all_protected=sum(r["all_protected"]for r in z),uniform_fallback=sum(r["selected"]=="uniform"for r in z),refused=sum(r["refused"]for r in z))
    return dict(scope="authored stationary kernel, compact metadata only, no source or native proof",rows=rows,summary=out)

if __name__=="__main__":
    d=run();Path(__file__).with_name("A04_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
