"""G07: explicit chart triplet synchronization, equal supplied maps.
Real HAPT gravity descriptors with deliberate chart rotations/noise/faults.
Independent CAL controls whether joint reconciliation is eligible.
"""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .region import SourcePin
from .transport import Transport,discrepancy
from .synchronization import synchronize,average_direct_and_via
from .benchmark_transport import fit
from .benchmark_hapt_region import physical,PAIRS
from ..orange_spatial_atlas.benchmark_hapt_atlas import load


def run(path):
    events,users=load(path); X=np.stack([v for u in users for a in PAIRS for v in physical(events[u,a])]); G=np.array([u for u in users for a in PAIRS for _ in range(2)]);rows=[]
    for seed in (7109,8123,9337,9901):
        rng=np.random.default_rng(seed); perm=rng.permutation(users)
        idx=[np.flatnonzero(np.isin(G,g))for g in(perm[:4],perm[4:8],perm[8:12],perm[12:19],perm[19:])]
        for noise in (.01,.04,.12):
            charts={}
            for k in ('A','B','C'):
                r,_=np.linalg.qr(rng.normal(size=(3,3)));t=rng.normal(size=3)
                charts[k]=X@r.T+t+rng.normal(scale=noise,size=X.shape)
            versions={f'fit-{i}':'1'for i in range(3)}
            direct=[fit(charts[a][idx[i]],charts[b][idx[i]],a,b,SourcePin(f'fit-{i}','1'))for i,(a,b)in enumerate((('A','B'),('B','C'),('A','C')))]
            for fault in (False,True):
                ab,bc,ac=direct
                if fault:
                    theta=.3;r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
                    bc=Transport(bc.scope,bc.context,bc.start,bc.end,r@bc.rotation,bc.shift,bc.pins)
                base=(ab,bc,ac)
                start=perf_counter();pair=tuple(average_direct_and_via(d,v,versions=versions)for d,v in zip(base,(ac.then(bc.inverse()),ab.inverse().then(ac),ab.then(bc))));pair_ms=(perf_counter()-start)*1000
                start=perf_counter();joint=synchronize(ab,bc,ac,versions=versions);joint_ms=(perf_counter()-start)*1000;js=(joint.ab,joint.bc,joint.ac)
                def scores(ms,index):
                    return [float(np.sqrt(np.mean((m.apply(charts[m.start][index],versions=versions)-charts[m.end][index])**2)))for m in ms]
                cal={k:scores(v,idx[3])for k,v in [('direct',base),('pair',pair),('joint',js)]};held={k:scores(v,idx[4])for k,v in [('direct',base),('pair',pair),('joint',js)]}
                # Promotion only against stronger of direct and pair, independently CAL.
                incumbent=min(('direct','pair'),key=lambda k:np.mean(cal[k]));
                chosen='joint' if np.mean(cal['joint'])<.95*np.mean(cal[incumbent]) and all(a<=1.1*b for a,b in zip(cal['joint'],cal[incumbent])) else incumbent
                closures={k:max(discrepancy(v[0].then(v[1]),v[2],versions=versions))for k,v in [('direct',base),('pair',pair),('joint',js)]}
                rows.append(dict(seed=seed,noise=noise,fault=fault,cal=cal,held=held,selected=chosen,incumbent=incumbent,closures=closures,pair_ms=pair_ms,joint_ms=joint_ms,joint_workspace_numeric_bytes=joint.workspace_numeric_bytes,per_map_numeric_bytes=js[0].rotation.nbytes+js[0].shift.nbytes,fit_groups=12,cal_groups=7,held_groups=10))
    summary={}
    for fault in (False,True):
        rr=[r for r in rows if r['fault']==fault]
        summary[str(fault)]=dict(panels=len(rr),joint_promoted=sum(r['selected']=='joint'for r in rr),mean_held={k:float(np.mean([np.mean(r['held'][k])for r in rr]))for k in ('direct','pair','joint')},selected_mean_held=float(np.mean([np.mean(r['held'][r['selected']])for r in rr])),max_joint_closure=max(r['closures']['joint']for r in rr),median_joint_ms=median(r['joint_ms']for r in rr),median_pair_ms=median(r['pair_ms']for r in rr))
    return dict(caveat='Explicit flat triplet, deliberate noisy chart transforms of real HAPT physical descriptors. All methods given same 3 FIT maps; same numeric map widths, synchronization workspace separate. No optimization certificate, curvature holonomy, HKB read, native/semantic proof. CAL gate selects only if 5% improvements vs stronger direct/pair mean and no edge >10% loss. Groups recur across panels.',source='https://doi.org/10.24432/C54G7M',participants=len(users),summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
