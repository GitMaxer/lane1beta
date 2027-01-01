"""A55 local noise refresh on actual observed HAPT C; exact candidate bytes
vs full separable recomputation; independent factors not overwritten."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .geometry import make_geometry
from .factor_manifold import FactorManifold
from .benchmark_hapt_atlas import load,descriptor,PHRASES,HAPT_SHA
from .benchmark_blue_hmt_roles import unit
def run(path):
    events,users=load(path);records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);X=np.stack([r[2]for r in records]);rows=[]
    for seed in (11501,11502,11503):
        rng=np.random.default_rng(seed);u=rng.permutation(users);h=np.flatnonzero(np.isin(user,u[19:]));x=X[h]
        for width in (64,256,512):
            g=make_geometry(seed+10000,'local',dimension=width);m=FactorManifold(g);t=g.encode(x)
            q=t+.45*unit(rng.normal(size=t.shape))*np.linalg.norm(t,axis=1,keepdims=True)
            full_times=[];local_times=[];errors=[];protected=0;count=0;parity=0
            axes=[0,2,4]
            for i,v in enumerate(q):
                old=m.project(v);axis=axes[i%3];delta=np.eye(5)[axis]
                mask=g.support(delta).repeat(2);new=v.copy();new[mask]+=.2*unit(rng.normal(size=int(mask.sum())))*np.linalg.norm(v[mask])
                start=time.perf_counter_ns();p=m.update(old,new);local_times.append(time.perf_counter_ns()-start)
                start=time.perf_counter_ns();f=m.project(new);full_times.append(time.perf_counter_ns()-start)
                assert np.array_equal(p.code,f.code)and np.array_equal(p.coordinates,f.coordinates)
                unaffected=np.ones(width,bool)
                for ix,rr in m.parts:
                    if axis in ix:unaffected[2*rr]=False;unaffected[2*rr+1]=False
                assert np.array_equal(p.code[unaffected],old.code[unaffected]);protected+=int(unaffected.sum());count+=p.recomputed;parity+=1
                errors.append(float(np.linalg.norm(p.code-t[i])/np.linalg.norm(t[i])))
            z=dict(seed=seed,width=width,records=len(h),parity=parity,protected_coords=protected,recomputed_components=count,full_components=len(m.parts)*len(h),relative_C=float(np.mean(errors)),median_local_us=float(np.median(local_times)/1000),median_full_us=float(np.median(full_times)/1000))
            rows.append(z);print(z,flush=True)
    return dict(scope='HAPT measured point geometry with synthetic local perturbation, full exact candidate recomputation, no source modification',archive=HAPT_SHA,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();d=run(a.hapt);Path(__file__).with_name('A55_RESULTS.json').write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
