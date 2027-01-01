"""A03 independent seeds, learn geometry scales with retained pure anchors."""
from pathlib import Path
import json
import numpy as np
from .benchmark_geometry import points
from .learned_spectrum import Metric,fit,spectrum,pair_score
from .weighted_spectrum import calibrate

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run():
    rows=[]
    for seed in range(7301,7313):
        rng=np.random.default_rng(seed);B=rng.normal(size=(4,4));A=.75*np.eye(4)+B.T@B/3
        true=Metric(A,1.2,11);other=Metric(1.7*A,.25,11)
        f1,f2=points(rng,256),points(rng,256)
        c1,c2=points(rng,128),points(rng,128)
        h1,h2=points(rng,512),points(rng,512)
        fy=np.clip(true.similarity(f1,f2)*np.exp(rng.normal(0,.025,256)),1e-10,1.)
        cy=true.similarity(c1,c2);hy=true.similarity(h1,h2);negative=other.similarity(h1,h2)
        m=fit(f1,f2,fy)
        for layout in ("local","mixed","dense"):
            g=spectrum(m,seed+10000,layout,64);w,chosen=calibrate(g,f1,f2,fy,c1,c2,cy)
            u=pair_score(g,h1,h2);v=w.kernel(h1,h2)
            move=np.array([.1,0,0,0,0]);protected=~g.support(move)
            x=h1.copy();x[:,0]*=.8;C=w.encode(x);mp=w.rotate(C,move)
            assert np.array_equal(C[:,protected.repeat(2)].view("uint64"),mp[:,protected.repeat(2)].view("uint64"))
            assert np.all(w.lower_chord(h1,h2)<=np.linalg.norm(w.encode(h1)-w.encode(h2),axis=1)+1e-12)
            rows.append(dict(seed=seed,layout=layout,uniform=rmse(u,hy),weighted=rmse(v,hy),
                uniform_cal=rmse(pair_score(g,c1,c2),cy),weighted_cal=rmse(w.kernel(c1,c2),cy),
                shifted=rmse(v,negative),fixed_mass=float(protected.mean()),weighted_mass=w.protected_mass(move),
                protected_exact=int(protected.sum()*2*len(x)),selected=chosen[0][0],
                point_fp32_bytes=256, spectrum_fp64_bytes=1280, weights_fp64_bytes=256,
                max_rotation_error=float(np.max(abs(mp-w.encode(x+move)))) ))
    out={}
    for layout in ("local","mixed","dense"):
        z=[r for r in rows if r["layout"]==layout]
        out[layout]={k:float(np.mean([r[k]for r in z]))for k in ("uniform","weighted","uniform_cal","weighted_cal","shifted","fixed_mass","weighted_mass")}
        out[layout]["held_wins"]=sum(r["weighted"]<r["uniform"] for r in z)
    return dict(scope="authored stationary observed kernel; independent seed and held, not native",rows=rows,summary=out)

if __name__=="__main__":
    d=run();Path(__file__).with_name("A03_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
