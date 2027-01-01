"""Registered A01 component campaign, equal payload, seeds 7101..7112.
No fitted parameters, no category or speech claims.
"""
import json
from pathlib import Path
import numpy as np
from .geometry import AXES,make_geometry

SEEDS=tuple(range(7101,7113))
LAYOUTS=("local","alternate","bridge","dense")
DIMS=(64,256,512)

def points(rng,n):
    x=rng.uniform(-1,1,(n,5));x[:,3]=(x[:,3]+1)/2;x[:,4]*=np.pi
    return x

def distance(a,b):
    d=a-b;d[...,4]=(d[...,4]+np.pi)%(2*np.pi)-np.pi
    scale=np.array([.5,.5,.5,.25,np.pi/2])
    return np.sqrt(np.sum((d/scale)**2,axis=-1))

def run():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        x=points(rng,256);q=points(rng,96);a=points(rng,512);b=points(rng,512)
        gt=distance(q[:,None,:],x[None,:,:]);want=gt.argmin(1)
        # Exact source-space oracle Gaussian similarity; this is one authored
        # physical metric, not semantics. No data labels enter spectrum.
        true_k=np.exp(-distance(a,b)**2/2)
        for dim in DIMS:
            noise=rng.normal(size=(len(q),dim))
            noise*=.12/np.linalg.norm(noise,axis=1,keepdims=True)
            for layout in LAYOUTS:
                g=make_geometry(seed,layout,dimension=dim)
                vx,vq,va,vb=map(g.encode,(x,q,a,b))
                raw=vq@vx.T;idx=raw.argmax(1);top=np.argsort(-raw,axis=1)[:,:5]
                # Same total perturbation dose at every layout and width,
                # scaling on wider norm separately reported.
                noisy=(vq+noise)@vx.T
                near=np.partition(raw,-2,axis=1)[:,-2:]
                delta=np.array([.1,0.,0.,0.,0.]);inside=q.copy();inside[:,0]=np.minimum(inside[:,0],.85)
                v0=g.encode(inside);y,vr=g.move(inside,delta)
                reverse=g.rotate(vr,-delta)
                lower=g.lower_chord(a,b);chord=np.linalg.norm(va-vb,axis=1)
                unaffected=(~g.support(delta)).repeat(2)
                rows.append(dict(seed=seed,layout=layout,dimension=dim,
                    kernel_rmse=float(np.sqrt(np.mean((g.similarity(va,vb)-true_k)**2))),
                    recall1=float(np.mean(idx==want)),
                    recall5=float(np.mean(np.any(top==want[:,None],axis=1))),
                    noisy_recall1=float(np.mean(noisy.argmax(1)==want)),
                    retained_after_noise=float(np.mean(noisy.argmax(1)==idx)),
                    median_margin=float(np.median(near.max(1)-near.min(1))),
                    mean_selected_true_distance=float(np.mean(gt[np.arange(len(q)),idx])),
                    max_transport_error=float(np.max(abs(vr-g.encode(y)))),
                    max_inverse_error=float(np.max(abs(reverse-v0))),
                    max_bound_violation=float(np.max(lower-chord)),
                    protected_coordinates=int(len(q)*unaffected.sum()),
                    protected_exact=bool(np.array_equal(vr[:,unaffected].view("uint64"),v0[:,unaffected].view("uint64"))),
                    pure_metric_rank=int(np.linalg.matrix_rank(g.local_metric())),
                    width_payload_fp32=dim*4,
                    spectrum_bytes=g.omega.nbytes,relative_noise=float(.12/np.sqrt(dim/64))))
    summary={}
    for dim in DIMS:
        for layout in LAYOUTS:
            z=[r for r in rows if r["dimension"]==dim and r["layout"]==layout]
            summary[f"{dim}/{layout}"]={k:float(np.mean([r[k] for r in z])) for k in ("kernel_rmse","recall1","recall5","noisy_recall1","retained_after_noise","mean_selected_true_distance","protected_coordinates","spectrum_bytes")}
    assert all(r["protected_exact"] and r["max_bound_violation"]<=1e-12 and r["max_transport_error"]<1e-12 for r in rows)
    return dict(scope="authored continuous five-axis geometry, not native or semantic",seeds=SEEDS,rows=rows,summary=summary)

if __name__=="__main__":
    out=run();Path(__file__).with_name("A01_RESULTS.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out["summary"],indent=2))
