"""A94 analytic local generator vs harmonic interpolation, direct code
propagation along actual measured gyro increments. Component timing only.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,PIN
from .spherical_atlas import SphericalBand,rotate_code
from .spherical_rotor_generators import apply_band,generators

def bands():
    return (SphericalBand(0,7,(1/8,)*8),SphericalBand(8,15,(1/8,)*8),SphericalBand(16,21,(1/6,)*6,28))
def run(seed,rec):
    rng=np.random.default_rng(seed);selected=[]
    for device in ('phone','watch'):
        ix=np.array([i for i,r in enumerate(rec)if r[1]==device]);selected.extend(map(int,rng.choice(ix,12,replace=False)))
    B=bands()
    for l in range(22):generators(l) # warm common analytic constants
    agg=[];path=[]
    for i in selected:
        u,dev,act,xm,ym,d,dt=rec[i];start=xm[0][None,:];y=ym[0];C=[b.encode(start)for b in B]
        R=Rotation.identity();targets=[]
        for r in Rotation.from_rotvec(-d):R=r*R;targets.append(R.apply(start[0]))
        r=R.as_rotvec()
        # Aggregate arbitrary rotation across all widths, compare numerical
        # interpolation and analytic generator with same degree layout.
        for n in (1,2,3):
            bs=B[:n];cs=C[:n];reference=np.concatenate([b.encode(R.apply(start))for b in bs],1);tim={}
            vals={}
            methods=['interpolation','expm','taylor'];rng.shuffle(methods)
            for m in methods:
                t0=time.perf_counter_ns()
                if m=='interpolation':z=[rotate_code(b,c,R)for b,c in zip(bs,cs)]
                else:z=[apply_band(b,c,r,taylor=m=='taylor')[0]for b,c in zip(bs,cs)]
                tim[m]=(time.perf_counter_ns()-t0)/1e6;vals[m]=np.concatenate(z,1)
            agg.append(dict(device=dev,width=vals['expm'].shape[1],timing_ms=tim,
               error={m:float(np.max(abs(v-reference)))for m,v in vals.items()},
               norm_error=float(abs(np.linalg.norm(vals['taylor'])-np.sqrt(n)))))
        # Actual chronological native-language-independent C64 evolution.
        reference=B[0].encode(np.asarray(targets));tim={};vals={};steps_taylor=0;fallback=0;orders=[]
        methods=['expm','taylor'];rng.shuffle(methods)
        for m in methods:
            z=C[0];trace=[];t0=time.perf_counter_ns()
            for step in -d:
                z,counts=apply_band(B[0],z,step,taylor=m=='taylor')
                trace.append(z[0].copy())
                if m=='taylor':
                    fallback+=sum(k<0 for k in counts);steps_taylor+=len(counts);orders.extend(k for k in counts if k>=0)
            tim[m]=(time.perf_counter_ns()-t0)/1e6;vals[m]=np.stack(trace)
        path.append(dict(device=dev,steps=len(d),timing_ms=tim,expm_max=float(np.max(abs(vals['expm']-reference))),
            taylor_max=float(np.max(abs(vals['taylor']-reference))),expm_taylor_max=float(np.max(abs(vals['expm']-vals['taylor']))),
            taylor_norm_error=float(np.max(abs(np.linalg.norm(vals['taylor'],axis=1)-1))),numeric_bound_blocks=steps_taylor,
            fallback=fallback,order_max=max(orders),order_mean=float(np.mean(orders)),measured_endpoint_chord=float(np.linalg.norm(R.apply(start[0])-y))))
    return dict(seed=seed,windows=len(selected),aggregate=agg,path=path)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rec,miss=load(a.root);out=[]
    for seed in (14401,14402,14403):
        out.append(run(seed,rec));print(seed,'windows',len(out[-1]['path']),'path max',max(x['taylor_max']for x in out[-1]['path']),flush=True)
        Path(__file__).with_name('A94_RESULTS.json').write_text(json.dumps(dict(scope='Actual WISDM gyro increments, analytic SO3 harmonic generators vs interpolation/expm, direct bounded Taylor C64 evolution, component timings and mathematical operator remainder bound excluding roundoff; not full pose/forecast/native',archive=PIN,source='https://doi.org/10.24432/C5HK59',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
